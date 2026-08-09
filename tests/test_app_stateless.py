import tempfile
from pathlib import Path

import numpy as np

import app


class _Predictor:
    def predict(self, signal, age, male):
        return {
            "score": 0.1,
            "tier": {
                "name": "Intermediate model-score tier",
                "color": "#B86B00",
            },
            "attention": np.linspace(0, 1, 1000),
        }


def test_upload_is_deleted_after_inference(monkeypatch):
    created = []
    real_named_temporary_file = tempfile.NamedTemporaryFile

    def tracked_file(*args, **kwargs):
        handle = real_named_temporary_file(*args, **kwargs)
        created.append(Path(handle.name))
        return handle

    parsed = {
        "success": True,
        "error_msg": "",
        "signal": np.zeros((12, 1000)),
        "signal_display": np.zeros((12, 1000)),
        "metadata": {"age": 50, "gender": "女"},
    }
    monkeypatch.setattr(app.tempfile, "NamedTemporaryFile", tracked_file)
    monkeypatch.setattr(app, "process_ecg_pdf", lambda _: parsed)
    monkeypatch.setattr(app, "_get_predictor", lambda: _Predictor())
    monkeypatch.setattr(app, "plot_ecg", lambda *_: "waveform")
    monkeypatch.setattr(app, "plot_attention", lambda *_: "attention")

    output = app.analyze_pdf(b"device-prefix%PDF-1.7\n", None, "Auto", True)
    assert output[-1].startswith("Analysis complete")
    assert len(created) == 1
    assert not created[0].exists()

