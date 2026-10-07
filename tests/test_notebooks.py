import json
from pathlib import Path


def test_notebooks_are_valid_and_models_are_deferred():
    notebooks = Path("notebooks")
    for path in notebooks.glob("*.ipynb"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["nbformat"] == 4
        assert payload["cells"]
    for name in ("BME_static_gnn.ipynb", "BME_gnn_gru.ipynb"):
        text = (notebooks / name).read_text(encoding="utf-8").lower()
        assert "deferred" in text
        assert '"cell_type":"code"' not in text
