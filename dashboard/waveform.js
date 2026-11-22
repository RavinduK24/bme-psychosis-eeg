"use strict";
const el = id => document.getElementById(id);
const metric = study.performance.find(row => row.model === "gp_riemann_equal_v1");
let recording;
el("dev").textContent = metric.development_auc.toFixed(3);
el("ext").textContent = metric.roc_auc.toFixed(3);
const correct = metric.tp + metric.tn;
el("accuracy").textContent = (100 * correct / metric.n_participants).toFixed(1) + "%";
el("interval").textContent = `The ensemble matched ${correct} of ${metric.n_participants} study labels. External ROC-AUC 95% interval: ${metric.roc_auc_lower.toFixed(3)}–${metric.roc_auc_upper.toFixed(3)}.`;
const local = location.protocol === "http:" && location.hostname === "127.0.0.1";
if (!local) {
  el("wave").disabled = true;
  el("status").textContent = "Start the local dashboard using the command in the project README.";
}
el("wave").onchange = () => {
  recording = null;
  el("result").hidden = el("qc").hidden = el("trace").hidden = true;
  el("empty").hidden = false;
  el("details").textContent = "First usable five-second window · Fz, Cz and Pz";
  el("analyse").disabled = !el("wave").files.length;
  el("status").textContent = "Ready to analyse on this Mac.";
};
el("analyse").onclick = async () => {
  const file = el("wave").files[0];
  el("wave").disabled = el("analyse").disabled = true;
  el("status").textContent = "Checking the recording and preparing the cleaned EEG. New recordings may take several minutes.";
  try {
    const response = await fetch("/analyse", {method:"POST", headers:{"X-Filename":encodeURIComponent(file.name)}, body:file});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    recording = data;
    el("empty").hidden = true;
    el("trace").hidden = el("qc").hidden = el("result").hidden = false;
    el("details").textContent = `First usable five-second window · ${data.windows} usable windows · ${data.channels} channels · ${data.trace_rate} Hz`;
    el("prediction").textContent = data.prediction ? "Psychosis group" : "Control group";
    el("score").textContent = data.score.toFixed(3);
    el("threshold").textContent = data.threshold.toFixed(3);
    const hits = data.prediction ? metric.tp : metric.tn;
    const total = hits + (data.prediction ? metric.fp : metric.fn);
    el("agreement").textContent = `For this predicted group, ${hits} of ${total} predictions (${Math.round(100 * hits / total)}%) matched the recorded label in cohort 2.`;
    el("status").textContent = data.cached ? "Matched the study waveform, loaded its cleaned EEG and calculated a fresh score." : "Cleaned the recording and calculated its score.";
    plotCleanedTrace(recording);
  } catch (error) {
    el("status").textContent = error.message;
  } finally {
    el("wave").disabled = el("analyse").disabled = false;
  }
};
window.addEventListener("resize", () => plotCleanedTrace(recording));
