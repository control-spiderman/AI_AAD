import numpy as np
import pytest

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


def test_upload_is_deleted_after_inference(monkeypatch, tmp_path):
    upload_dir = tmp_path / "gradio" / "fixture"
    upload_dir.mkdir(parents=True)
    upload = upload_dir / "test.pdf"
    upload.write_bytes(b"device-prefix%PDF-1.7\n")
    parsed = {
        "success": True,
        "error_msg": "",
        "signal": np.zeros((12, 1000)),
        "signal_display": np.zeros((12, 1000)),
        "metadata": {"age": 62, "gender": "女"},
    }
    monkeypatch.setattr(app.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(app, "process_ecg_pdf", lambda _: parsed)
    monkeypatch.setattr(app, "_get_predictor", lambda: _Predictor())
    monkeypatch.setattr(app, "plot_ecg", lambda *_: "waveform")
    monkeypatch.setattr(app, "plot_attention", lambda *_: "attention")

    output = app.analyze_pdf(
        str(upload),
        50,
        False,
        "Auto",
        True,
    )
    assert output[0] is None
    assert output[-1].startswith("Analysis complete")
    assert output[2]["age"] == 62
    assert not upload.exists()


def test_invalid_cached_upload_is_deleted(monkeypatch, tmp_path):
    upload_dir = tmp_path / "gradio" / "invalid"
    upload_dir.mkdir(parents=True)
    upload = upload_dir / "invalid.pdf"
    upload.write_bytes(b"not a pdf")
    monkeypatch.setattr(app.tempfile, "gettempdir", lambda: str(tmp_path))

    with pytest.raises(app.gr.Error):
        app.analyze_pdf(str(upload), 50, True, "Female", True)
    assert not upload.exists()
