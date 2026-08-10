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

EMPTY_RESULT_HTML = """
<section class="result-summary result-summary--empty">
  <div class="result-copy">
    <span class="result-label">PRESPECIFIED SCORE TIER</span>
    <strong>Awaiting analysis</strong>
    <p>Tier boundaries are fixed at 0.0462 and 0.4275.</p>
  </div>
  <div class="score-box">
    <span class="result-label">RAW MODEL SCORE</span>
    <strong>&mdash;</strong>
  </div>
</section>
"""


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
    name = html.escape(str(tier["name"]))
    if name.startswith("Low"):
        tone = "low"
    elif name.startswith("High"):
        tone = "high"
    else:
        tone = "intermediate"
    return f"""
    <section class="result-summary result-summary--{tone}">
      <div class="result-copy">
        <span class="result-label">PRESPECIFIED SCORE TIER</span>
        <strong>{name}</strong>
        <p>Tier boundaries were fixed on the development-centre validation set.</p>
      </div>
      <div class="score-box">
        <span class="result-label">RAW MODEL SCORE</span>
        <strong>{score:.4f}</strong>
      </div>
    </section>
    <p class="result-note">The raw score is not a calibrated disease probability.</p>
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
            "Analysis complete. Upload cache deleted.",
        )
    finally:
        uploaded_path.unlink(missing_ok=True)


CSS = """
:root {
  --ink: #18201e;
  --muted: #606a67;
  --line: #d8dddb;
  --surface: #ffffff;
  --canvas: #f3f5f4;
  --accent: #b42318;
  --teal: #0f6b5b;
  --amber: #9b5c09;
}

body { background: var(--canvas) !important; }
.gradio-container {
  box-sizing: border-box !important;
  width: 100% !important;
  max-width: 1240px !important;
  margin: 0 auto !important;
  padding: 22px 24px 40px !important;
  color: var(--ink) !important;
  font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}
.gradio-container * { letter-spacing: 0 !important; }

.product-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 24px;
  min-height: 86px;
  padding: 17px 22px;
  background: var(--ink);
  border-top: 4px solid var(--accent);
  border-radius: 4px;
  color: #ffffff;
}
.product-identity { display: flex; align-items: stretch; gap: 15px; min-width: 0; }
.product-rule { width: 3px; flex: 0 0 3px; background: #d64538; }
.product-eyebrow {
  margin: 0 0 3px !important;
  color: #aeb8b5 !important;
  font-size: 10px !important;
  font-weight: 700;
  text-transform: uppercase;
}
.product-header h1 {
  margin: 0 !important;
  color: #ffffff !important;
  font-size: 27px !important;
  line-height: 1.08 !important;
  font-weight: 720 !important;
}
.product-subtitle {
  margin: 5px 0 0 !important;
  color: #d7dddb !important;
  font-size: 13px !important;
}
.product-links { display: flex; align-items: center; gap: 18px; white-space: nowrap; }
.product-links a {
  color: #f1f4f3 !important;
  font-size: 12px;
  font-weight: 650;
  text-decoration: none !important;
  border-bottom: 1px solid #707a77;
  padding-bottom: 2px;
}
.product-links a:hover { border-bottom-color: #ffffff; }
.prototype-label {
  color: #d9a5a0;
  font-size: 10px;
  font-weight: 750;
  text-transform: uppercase;
}

.safety-notice {
  display: flex;
  align-items: center;
  gap: 11px;
  margin: 12px 0 28px;
  padding: 10px 2px 11px;
  border-bottom: 1px solid var(--line);
  color: #4e5754;
  font-size: 12px;
}
.safety-notice p { margin: 0 !important; }
.safety-notice strong { color: var(--ink); }
.safety-icon {
  display: inline-grid;
  place-items: center;
  width: 20px;
  height: 20px;
  flex: 0 0 20px;
  border: 1px solid #d9aaa5;
  border-radius: 50%;
  color: var(--accent);
  font-weight: 800;
}

.section-heading {
  display: flex;
  align-items: baseline;
  gap: 12px;
  margin: 0 0 12px;
}
.section-index {
  color: var(--accent);
  font-size: 10px;
  font-weight: 800;
}
.section-heading h2 {
  margin: 0 !important;
  color: var(--ink) !important;
  font-size: 17px !important;
  font-weight: 700 !important;
}
.panel-label {
  margin: 0 0 9px;
  color: var(--muted);
  font-size: 11px;
  font-weight: 750;
  text-transform: uppercase;
}
.input-spec {
  margin: 8px 1px 0;
  color: var(--muted);
  font-size: 11px;
  line-height: 1.45;
}

#input-workspace {
  align-items: stretch !important;
  gap: 22px !important;
  margin-bottom: 31px;
  padding: 17px 0 19px;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
}
#upload-column, #control-column { justify-content: flex-start !important; }
#control-column {
  padding-left: 22px;
  border-left: 1px solid var(--line);
}
#pdf-upload { min-height: 228px; }
#pdf-upload > div { min-height: 100%; }
#pdf-upload button { min-height: 188px; border-radius: 4px !important; }
#demographic-row { gap: 12px !important; }
#age-input, #sex-input { min-width: 0 !important; }
#sex-input { overflow: visible !important; }
#sex-input > .wrap {
  display: grid !important;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 4px !important;
}
#sex-input > .wrap label {
  justify-content: center !important;
  min-width: 0 !important;
  padding: 7px 5px !important;
}
#privacy-check { margin-top: 4px; }
#analyze-button {
  min-height: 42px;
  margin-top: 3px;
  border: 1px solid var(--ink) !important;
  border-radius: 4px !important;
  background: var(--ink) !important;
  color: #ffffff !important;
  font-weight: 720 !important;
}
#analyze-button:hover {
  border-color: var(--accent) !important;
  background: var(--accent) !important;
}
#status-output {
  min-height: 24px !important;
  color: var(--muted) !important;
  font-size: 11px !important;
}

#result-workspace {
  align-items: stretch !important;
  gap: 16px !important;
  margin-bottom: 18px;
}
#risk-column { min-width: 0 !important; }
#metadata-output { min-height: 154px; }
.result-summary {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 22px;
  min-height: 154px;
  padding: 22px 24px;
  border: 1px solid var(--line);
  border-left: 5px solid var(--muted);
  border-radius: 6px;
  background: var(--surface);
}
.result-summary--low { border-left-color: var(--teal); background: #f4faf8; }
.result-summary--intermediate { border-left-color: var(--amber); background: #fff9ef; }
.result-summary--high { border-left-color: var(--accent); background: #fff6f5; }
.result-summary--empty { border-left-color: #abb3b0; background: #fafbfa; }
.result-copy { min-width: 0; }
.result-copy strong {
  display: block;
  margin-top: 6px;
  color: var(--ink);
  font-size: 23px;
  line-height: 1.2;
}
.result-summary--low .result-copy strong { color: var(--teal); }
.result-summary--intermediate .result-copy strong { color: var(--amber); }
.result-summary--high .result-copy strong { color: var(--accent); }
.result-copy p {
  margin: 8px 0 0 !important;
  color: var(--muted);
  font-size: 11px;
}
.score-box {
  min-width: 170px;
  padding-left: 22px;
  border-left: 1px solid var(--line);
  text-align: right;
}
.score-box strong {
  display: block;
  margin-top: 5px;
  color: var(--ink);
  font-size: 31px;
  line-height: 1;
  font-variant-numeric: tabular-nums;
}
.result-label {
  display: block;
  color: var(--muted);
  font-size: 10px;
  font-weight: 800;
}
.result-note { margin: 7px 2px 0 !important; color: var(--muted); font-size: 11px; }

#visual-tabs { margin-top: 4px; }
#visual-tabs .tab-nav { border-bottom: 1px solid var(--line) !important; }
#visual-tabs button { border-radius: 0 !important; }
#waveform-panel, #attention-panel { min-height: 480px; }
.attention-note { margin-top: 8px; color: var(--muted); font-size: 11px; }

.app-footer {
  display: flex;
  justify-content: space-between;
  gap: 18px;
  margin-top: 24px;
  padding: 13px 0 0;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: 10px;
}

.gradio-container input, .gradio-container textarea,
.gradio-container .block, .gradio-container .form {
  border-color: var(--line) !important;
  border-radius: 4px !important;
  box-shadow: none !important;
}

@media (max-width: 760px) {
  #header-shell, #safety-shell, #input-heading-shell, #input-workspace,
  #result-heading-shell, #result-workspace, #visual-tabs, #footer-shell {
    width: calc(100% + 64px) !important;
    max-width: none !important;
    margin-left: -32px !important;
  }
  .product-header { align-items: flex-start; flex-direction: column; gap: 13px; padding: 15px 16px; }
  .product-header h1 { font-size: 24px !important; }
  .product-links { width: auto; justify-content: flex-start; gap: 20px; }
  .prototype-label { display: none; }
  .safety-notice { align-items: flex-start; margin-bottom: 22px; }
  #input-workspace { gap: 16px !important; padding-top: 14px; }
  #control-column { padding: 16px 0 0; border-top: 1px solid var(--line); border-left: 0; }
  #pdf-upload { min-height: 190px; }
  #pdf-upload button { min-height: 150px; }
  #demographic-row { flex-direction: column !important; }
  #result-workspace { flex-direction: column !important; }
  #result-workspace > .column {
    width: 100% !important;
    min-width: 0 !important;
    flex: 1 1 auto !important;
  }
  #risk-column, #risk-output, #risk-output .html-container, #risk-output .prose {
    width: 100% !important;
    max-width: 100% !important;
  }
  .result-summary { align-items: flex-start; flex-direction: column; min-height: 188px; padding: 18px; }
  .result-copy strong { font-size: 20px; }
  .score-box { width: 100%; min-width: 0; padding: 14px 0 0; border-top: 1px solid var(--line); border-left: 0; text-align: left; }
  .score-box strong { font-size: 27px; }
  #waveform-panel, #attention-panel { min-height: 360px; }
  .app-footer { align-items: flex-start; flex-direction: column; gap: 5px; }
}
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(
        title="TAAD-ECG Research Demo",
        analytics_enabled=False,
        delete_cache=(60, 60),
    ) as demo:
        gr.HTML(
            """
            <header class="product-header">
              <div class="product-identity">
                <span class="product-rule" aria-hidden="true"></span>
                <div>
                  <p class="product-eyebrow">ECG RESEARCH SCREENING</p>
                  <h1>TAAD-ECG</h1>
                  <p class="product-subtitle">Acute type A aortic dissection</p>
                </div>
              </div>
              <nav class="product-links" aria-label="Project resources">
                <a href="https://github.com/control-spiderman/AI_AAD" target="_blank" rel="noopener">Source</a>
                <a href="https://huggingface.co/tyy-sjtu/TAAD-ECG" target="_blank" rel="noopener">Model</a>
                <span class="prototype-label">Research prototype</span>
              </nav>
            </header>
            """,
            elem_id="header-shell",
        )
        gr.HTML(
            """
            <section class="safety-notice">
              <span class="safety-icon" aria-hidden="true">!</span>
              <p><strong>Research use only.</strong> This system is not a medical device and does not diagnose or exclude aortic dissection. Upload only de-identified ECGs.</p>
            </section>
            """,
            elem_id="safety-shell",
        )

        gr.HTML(
            "<div class='section-heading'><span class='section-index'>01</span>"
            "<h2>ECG report and covariates</h2></div>",
            elem_id="input-heading-shell",
        )
        with gr.Row(equal_height=False, elem_id="input-workspace"):
            with gr.Column(scale=7, min_width=340, elem_id="upload-column"):
                gr.HTML("<div class='panel-label'>Input report</div>")
                pdf_file = gr.File(
                    label="De-identified vector ECG PDF (.pdf)",
                    file_types=[".pdf"],
                    type="filepath",
                    elem_id="pdf-upload",
                )
                gr.HTML(
                    "<p class='input-spec'>Supported format: vector 4 x 3 layout with a lead-II rhythm strip; maximum file size 20 MB.</p>"
                )
            with gr.Column(scale=5, min_width=320, elem_id="control-column"):
                gr.HTML("<div class='panel-label'>Covariate overrides</div>")
                use_age_override = gr.Checkbox(
                    label="Use manual age instead of PDF value",
                    value=False,
                    elem_id="age-toggle",
                )
                with gr.Row(elem_id="demographic-row"):
                    age_override = gr.Number(
                        label="Age override (years)",
                        value=50,
                        minimum=0,
                        maximum=120,
                        precision=0,
                        scale=2,
                        min_width=100,
                        elem_id="age-input",
                    )
                    sex_override = gr.Radio(
                        ["Auto", "Female", "Male"],
                        value="Auto",
                        label="Sex override",
                        scale=4,
                        min_width=210,
                        elem_id="sex-input",
                    )
                deidentified = gr.Checkbox(
                    label="I confirm this PDF contains no direct patient identifiers",
                    value=False,
                    elem_id="privacy-check",
                )
                analyze = gr.Button(
                    "Run ECG analysis",
                    variant="primary",
                    elem_id="analyze-button",
                )
                status = gr.Textbox(
                    show_label=False,
                    interactive=False,
                    container=False,
                    elem_id="status-output",
                )

        gr.HTML(
            "<div class='section-heading'><span class='section-index'>02</span>"
            "<h2>Screening output</h2></div>",
            elem_id="result-heading-shell",
        )
        with gr.Row(equal_height=False, elem_id="result-workspace"):
            with gr.Column(scale=7, min_width=360, elem_id="risk-column"):
                result = gr.HTML(value=EMPTY_RESULT_HTML, elem_id="risk-output")
            with gr.Column(scale=5, min_width=320):
                metadata = gr.JSON(
                    value={},
                    label="Extracted non-identifying ECG fields",
                    elem_id="metadata-output",
                )

        with gr.Tabs(elem_id="visual-tabs"):
            with gr.Tab("ECG waveform"):
                waveform_plot = gr.Plot(
                    label="Reconstructed 12-lead ECG",
                    elem_id="waveform-panel",
                )
            with gr.Tab("Model attention"):
                attention_plot = gr.Plot(
                    label="Last-layer cross-attention",
                    elem_id="attention-panel",
                )
                gr.HTML(
                    "<p class='attention-note'>Attention highlights model-weighted time regions and is not a causal explanation.</p>"
                )

        gr.HTML(
            """
            <footer class="app-footer">
              <span>TAAD-ECG public research release</span>
              <span>Uploaded content is processed for the current request and is not written to an application database.</span>
            </footer>
            """,
            elem_id="footer-shell",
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
