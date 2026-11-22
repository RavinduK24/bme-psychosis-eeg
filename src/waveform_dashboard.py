"""Loopback-only EEG waveform demo using the frozen study ensemble."""
import argparse
import filecmp
import json
import tempfile
import threading
import traceback
import webbrowser
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import unquote

import joblib
import numpy as np
import pandas as pd

from .config import ProjectPaths, config_hash, load_config
from .features import aggregate_subject_artifacts, artifact_is_current
from .models import continuous_scores
from .preprocessing import preprocess_subject
from .riemann_baseline import participant_covariance

PROJECT = Path(__file__).resolve().parents[1]
MODEL = "gp_riemann_equal_v1"
ANALYSIS_LOCK = threading.Lock()
MAX_BYTES = 512 * 1024**2


def analyse(upload, work, config):
    paths = ProjectPaths.from_config(config)
    frozen = paths.results / "external_top5_v1/frozen"
    manifest = json.loads((frozen / "manifest.json").read_text())
    provenance = manifest["development_provenance"]
    if config_hash(config) != provenance["config_hash"]:
        raise ValueError("The preprocessing settings differ from the frozen study model.")
    channels = provenance["channels"]
    artifact = work / "clean.npz"
    record = {"vhdr_path": str(upload)}
    if upload.suffix.lower() == ".eeg":
        index = pd.read_parquet(paths.processed / "manifest.parquet",
                                columns=["eeg_path", "artifact_path", "vhdr_path", "channel_types"])
        matches = index[index.eeg_path.map(lambda value: Path(str(value)).name == upload.name)]
        if len(matches) != 1 or not filecmp.cmp(upload, matches.iloc[0].eeg_path, shallow=False):
            raise ValueError("Choose an original .eeg file from the downloaded study, or a self-contained EDF.")
        record = matches.iloc[0].to_dict()
        cached = Path(record["artifact_path"])
        if cached.is_file() and artifact_is_current(cached, config_hash(config)):
            artifact = cached

    reused = artifact != work / "clean.npz"
    if not reused:
        preprocess_subject(record, config, channels, artifact)
    with np.load(artifact, allow_pickle=False) as data:
        if not bool(data["qc_pass"]):
            raise ValueError("Recording could not be scored. " + str(data["exclusion_reason"]))
        if data["channels"].tolist() != channels:
            raise ValueError("Electrode order differs from the trained model.")
        waves = data["x_clean_eeg"]
        cov = pd.DataFrame(participant_covariance(waves).reshape(1, -1))
        shown = ["Fz", "Cz", "Pz"]
        traces = (waves[0, [channels.index(ch) for ch in shown]] * 1e6).tolist()
        windows = len(waves)
    # The shared feature exporter expects study metadata. Only locked EEG columns enter the model.
    row = dict(participant_id="upload", cohort="upload", role="inference", label=-1,
               diagnosis="unknown", acquisition="unknown", artifact_path=str(artifact))
    features = aggregate_subject_artifacts(pd.DataFrame([row]), work, work / "features.parquet")
    scores = []
    for model, frame in (("gaussian_process", features), ("riemann_lr", cov)):
        lock = joblib.load(frozen / f"{model}.joblib")
        score = float(continuous_scores(lock["estimator"], frame[lock["feature_columns"]])[0])
        if not np.isfinite(score):
            raise ValueError("The model returned an invalid score.")
        scores.append(score)
    score = sum(scores) / 2
    threshold = manifest["thresholds"][MODEL]
    return dict(score=score, threshold=threshold, prediction=int(score >= threshold),
                traces=traces, trace_channels=shown, trace_rate=config["preprocessing"]["target_sfreq"],
                windows=windows, channels=len(channels), cached=reused)


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if self.path != "/analyse" or self.headers.get("Origin") != origin:
            self.send_error(403)
            return
        try:
            name = unquote(self.headers.get("X-Filename", ""))
            length = int(self.headers.get("Content-Length", "0"))
            if Path(name).name != name or Path(name).suffix.lower() not in {".edf", ".eeg"}:
                raise ValueError("Choose a study .eeg file or an EDF recording.")
            if not 0 < length <= MAX_BYTES:
                raise ValueError("Choose a nonempty recording up to 512 MiB.")
            with tempfile.TemporaryDirectory() as temporary:
                work = Path(temporary)
                upload = work / name
                remaining = length
                with upload.open("wb") as dest:
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 1024**2))
                        if not chunk:
                            raise ValueError("The upload was interrupted.")
                        dest.write(chunk)
                        remaining -= len(chunk)
                with ANALYSIS_LOCK:
                    result = analyse(upload, work, self.server.config)
            status = 200
        except ValueError as error:
            status, result = 422, {"error": str(error)}
        except Exception:
            traceback.print_exc()
            status, result = 500, {"error": "Analysis stopped. See the dashboard Terminal for details."}
        payload = json.dumps(result, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.yaml", help="Configuration used to freeze the study ensemble")
    args = parser.parse_args()
    config = load_config(args.config)
    handler = partial(Handler, directory=str(PROJECT / "dashboard"))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        server.config = config
        url = f"http://127.0.0.1:{server.server_port}/waveform.html"
        print(f"Open {url} on this Mac. Keep this window open during the demo.")
        webbrowser.open(url)
        server.serve_forever()
