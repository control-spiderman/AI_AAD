"""Stateless Gradio application for the TAAD-ECG research demo."""

from __future__ import annotations

import html
import os
import sys
import tempfile
import threading
from pathlib import Path

import gradio as gr

try:
    import spaces
except ImportError:
    class _LocalSpaces:
        @staticmethod
        def GPU(*, duration=None):
            del duration

            def decorator(function):
                return function

            return decorator

    spaces = _LocalSpaces()

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from taad_ecg.pdf import process_ecg_pdf
from taad_ecg.predictor import TAADPredictor
from taad_ecg.visualization import plot_attention, plot_ecg

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_PREDICTOR = None
_PREDICTOR_LOCK = threading.Lock()


def _get_predictor() -> TAADPredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        with _PREDICTOR_LOCK:
            if _PREDICTOR is None:
                _PREDICTOR = TAADPredictor()
    return _PREDICTOR


@spaces.GPU(duration=60)
def _run_model_inference(signal, age: float, male: bool):
    return _get_predictor().predict(signal, age=age, male=male)


def _resolve_demographics(metadata: dict, age_override, use_age_override, sex_override):
    age = float(age_override) if use_age_override else metadata.get("age")
    if age is None:
        raise gr.Error("Age was not found in the PDF. Enable the manual age override.")

    if sex_override == "Male":
        sex = "Male"
    elif sex_override == "Female":
        sex = "Female"
    elif metadata.get("gender") == "男":
        sex = "Male"
    elif metadata.get("gender") == "女":
        sex = "Female"
    else:
        raise gr.Error("Sex was not found in the PDF. Select a sex override.")
    return age, sex


def _risk_html(score: float, tier: dict) -> str:
    color = html.escape(str(tier["color"]))
    name = html.escape(str(tier["name"]))
    return f"""
    <section class="result-band" style="border-left-color:{color}">
      <div>
        <span class="result-label">PRESPECIFIED SCORE TIER</span>
        <strong style="color:{color}">{name}</strong>
      </div>
      <div class="score-box">
        <span class="result-label">RAW MODEL SCORE</span>
        <strong>{score:.4f}</strong>
      </div>
    </section>
    <p class="result-note">The raw score is not a calibrated disease probability. Tier boundaries were fixed on the development-centre validation set (0.0462 and 0.4275).</p>
    """


def _validated_upload_path(file_path) -> Path:
    if not file_path:
        raise gr.Error("Select a vector ECG PDF.")
    path = Path(str(file_path)).expanduser().resolve(strict=True)
    temporary_root = Path(tempfile.gettempdir()).resolve()
    try:
        path.relative_to(temporary_root)
    except ValueError as error:
        raise gr.Error("The upload was not placed in the server temporary directory.") from error
    if not any(part.startswith("gradio") for part in path.parts):
        raise gr.Error("The upload path is outside the Gradio cache.")
    if path.suffix.lower() != ".pdf":
        raise gr.Error("The uploaded file must use the .pdf extension.")
    return path


def analyze_pdf(
    file_path,
    age_override,
    use_age_override,
    sex_override,
    deidentified,
):
    if not deidentified:
        raise gr.Error("Confirm that the PDF is de-identified before analysis.")
    uploaded_path = _validated_upload_path(file_path)
    try:
        if uploaded_path.stat().st_size > MAX_UPLOAD_BYTES:
            raise gr.Error("The PDF exceeds the 20 MB upload limit.")
        with uploaded_path.open("rb") as handle:
            header = handle.read(1024)
        if b"%PDF-" not in header:
            raise gr.Error("The uploaded file is not a valid PDF.")

        parsed = process_ecg_pdf(str(uploaded_path))
        if not parsed["success"]:
            raise gr.Error(parsed["error_msg"])

        metadata = dict(parsed["metadata"])
        age, sex = _resolve_demographics(
            metadata,
            age_override,
            use_age_override,
            sex_override,
        )
        metadata["age"] = age
        metadata["gender"] = "男" if sex == "Male" else "女"

        prediction = _run_model_inference(
            parsed["signal"],
            age=age,
            male=sex == "Male",
        )
        public_metadata = {
            "age": age,
            "sex": sex,
            "heart_rate_bpm": metadata.get("heart_rate"),
            "PR_ms": metadata.get("PR_ms"),
            "QRS_ms": metadata.get("QRS_ms"),
            "QRS_axis_degrees": metadata.get("QRS_axis"),
            "QT_ms": metadata.get("QT_ms"),
            "QTc_ms": metadata.get("QTc_ms"),
            "reported_ECG_findings": metadata.get("ecg_phenotype") or None,
        }
        waveform = plot_ecg(parsed["signal_display"], metadata)
        attention = plot_attention(
            parsed["signal_display"],
            prediction["attention"],
            metadata,
        )
        return (
            None,
            _risk_html(prediction["score"], prediction["tier"]),
            public_metadata,
            waveform,
            attention,
            "Analysis complete. The uploaded cache file has been deleted.",
        )
    finally:
        uploaded_path.unlink(missing_ok=True)


CSS = """
:root { --ink:#171717; --muted:#626262; --line:#d7d7d7; --accent:#b42318; --teal:#147d64; }
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; color: var(--ink); }
.app-header { border-bottom: 2px solid var(--ink); padding: 12px 0 16px; margin-bottom: 18px; }
.app-header h1 { font-size: 27px !important; line-height: 1.15 !important; margin: 0 0 6px !important; letter-spacing: 0 !important; }
.app-header p { color: var(--muted); margin: 0 !important; font-size: 14px; }
.notice { border: 1px solid #e0b4b0; border-left: 4px solid var(--accent); border-radius: 6px; padding: 10px 12px; background: #fffafa; font-size: 13px; }
.result-band { display:flex; justify-content:space-between; gap:18px; align-items:center; border:1px solid var(--line); border-left:5px solid; border-radius:6px; padding:16px 18px; background:#fff; }
.result-band strong { display:block; font-size:20px; margin-top:4px; letter-spacing:0; }
.score-box { min-width:155px; text-align:right; border-left:1px solid var(--line); padding-left:18px; }
.result-label { display:block; color:var(--muted); font-size:11px; font-weight:700; letter-spacing:0; }
.result-note { color:var(--muted); font-size:12px; margin:8px 2px 0; }
button.primary { background:var(--ink) !important; border-color:var(--ink) !important; }
.footer-note { color:var(--muted); font-size:12px; border-top:1px solid var(--line); padding-top:12px; margin-top:14px; }
@media (max-width: 680px) { .result-band { align-items:flex-start; flex-direction:column; } .score-box { border-left:0; border-top:1px solid var(--line); padding:10px 0 0; text-align:left; width:100%; } }
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(
        title="TAAD-ECG Research Demo",
        analytics_enabled=False,
        delete_cache=(60, 60),
    ) as demo:
        gr.HTML(
            "<header class='app-header'><h1>TAAD-ECG Research Demo</h1>"
            "<p>AI screening from a supported 12-lead vector ECG PDF</p></header>"
        )
        gr.HTML(
            "<div class='notice'><strong>Research use only.</strong> This system is not a medical device and does not diagnose or exclude aortic dissection. Upload only de-identified ECGs.</div>"
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=320):
                pdf_file = gr.File(
                    label="De-identified vector ECG PDF",
                    file_types=[".pdf"],
                    type="filepath",
                )
                with gr.Row():
                    with gr.Column():
                        use_age_override = gr.Checkbox(
                            label="Override age from PDF",
                            value=False,
                        )
                        age_override = gr.Number(
                            label="Manual age",
                            value=50,
                            minimum=0,
                            maximum=120,
                            precision=0,
                        )
                    sex_override = gr.Radio(
                        ["Auto", "Female", "Male"],
                        value="Auto",
                        label="Sex override",
                    )
                deidentified = gr.Checkbox(
                    label="I confirm this PDF contains no direct patient identifiers",
                    value=False,
                )
                analyze = gr.Button("Analyze ECG", variant="primary")
                status = gr.Textbox(label="Status", interactive=False)
            with gr.Column(scale=7, min_width=360):
                result = gr.HTML(label="Model output")
                metadata = gr.JSON(label="Extracted non-identifying fields")

        with gr.Tabs():
            with gr.Tab("ECG waveform"):
                waveform_plot = gr.Plot(label="Reconstructed 12-lead ECG")
            with gr.Tab("Model attention"):
                attention_plot = gr.Plot(label="Last-layer cross-attention")
                gr.Markdown(
                    "Attention highlights model-weighted time regions and is not a causal explanation."
                )

        gr.HTML(
            "<p class='footer-note'>Supported input: the vector 4 x 3 plus rhythm-strip PDF layout validated in the study. Scanned PDFs and other vendor layouts may not parse correctly. Uploaded content is processed for the current request and is not written to an application database.</p>"
        )

        analyze.click(
            fn=analyze_pdf,
            inputs=[
                pdf_file,
                age_override,
                use_age_override,
                sex_override,
                deidentified,
            ],
            outputs=[
                pdf_file,
                result,
                metadata,
                waveform_plot,
                attention_plot,
                status,
            ],
            api_name="predict",
        )
    return demo


demo = build_demo()
demo.queue(default_concurrency_limit=1, max_size=8)


if __name__ == "__main__":
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        show_error=True,
        max_file_size=MAX_UPLOAD_BYTES,
        css=CSS,
    )
