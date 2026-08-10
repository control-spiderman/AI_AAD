---
title: TAAD-ECG Research Demo
emoji: "\U0001F493"
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.12.0
python_version: "3.10"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Research-only TAAD warning from a supported vector ECG PDF.
models:
  - tyy-sjtu/TAAD-ECG
tags:
  - ecg
  - aortic-dissection
  - medical-ai
preload_from_hub:
  - tyy-sjtu/TAAD-ECG taad_ecg_inference.pt d8730156020ef53be51e5e1dceaa692ad60bc2ec
---

# TAAD-ECG

TAAD-ECG is the research implementation accompanying **"An AI-enabled electrocardiographic warning signal for acute type A aortic dissection at chest-pain triage."** It reconstructs a 12-lead waveform from a supported vector ECG PDF and returns the model's raw score, a prespecified three-tier score stratum, and a last-layer cross-attention map.

- **Interactive demo:** [Hugging Face Space](https://huggingface.co/spaces/tyy-sjtu/TAAD-ECG-Demo)
- **Model weights:** [Hugging Face Model Hub](https://huggingface.co/tyy-sjtu/TAAD-ECG)
- **Source code:** [GitHub](https://github.com/control-spiderman/AI_AAD)

## Scope

This repository is an inference-only, stateless public release. It does not contain clinical datasets, patient records, training exports, hospital-specific databases, retrospective review screens, or simulated prediction fallbacks.

The included PDF parser has been validated for the vector **4 x 3 plus lead-II rhythm-strip** layout used in the study. It is not a universal ECG PDF or scanned-image parser. Age and sex are extracted where available and can be supplied manually when absent.

## Research Use Only

TAAD-ECG is not a medical device and is not intended to diagnose, exclude, monitor, or determine treatment for aortic dissection. The raw output is not a calibrated disease probability. A low model-score tier must not be used to withhold aortic imaging or other clinically indicated care.

Do not upload identifiable clinical records to the public demo. The application deletes the uploaded PDF cache file immediately after inference, does not include an application database, and configures generated cache artifacts for removal after 60 seconds. Users remain responsible for de-identification and for the data-handling terms of the hosting service.

## Model Output

The public release uses the validation-derived thresholds reported in the manuscript:

| Raw model score | Output tier |
| --- | --- |
| `< 0.0462` | Low model-score tier |
| `0.0462 to < 0.4275` | Intermediate model-score tier |
| `>= 0.4275` | High model-score tier |

These labels describe model-score strata, not diagnoses or individual probabilities.

## Installation

Python 3.10 or later is required.

```bash
git clone https://github.com/control-spiderman/AI_AAD.git
cd AI_AAD
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

The first prediction downloads `taad_ecg_inference.pt` from the model repository. To use a local bundle instead:

```bash
export TAAD_ECG_BUNDLE=/absolute/path/to/taad_ecg_inference.pt
```

## Command-Line Inference

Use only a de-identified, supported vector PDF:

```bash
python scripts/predict_pdf.py deidentified_ecg.pdf
```

If demographic fields cannot be extracted:

```bash
python scripts/predict_pdf.py deidentified_ecg.pdf --age 62 --sex female
```

## Local Demo

```bash
python app.py
```

Open `http://127.0.0.1:7860`.

## Compact Inference Bundle

The trained text query is fixed. The release therefore stores its final 512-dimensional query representation and omits the approximately 1.2 GB text encoder from runtime. The exported bundle contains the ECG backbone, the text-query network, the fixed query representation, release metadata, and threshold metadata. `scripts/export_inference_bundle.py` recreates this bundle from the trusted research checkpoint and local text model.

## Testing

```bash
pytest
```

An optional parser integration test can be run against a private de-identified fixture without adding it to the repository:

```bash
TAAD_ECG_TEST_PDF=/absolute/path/to/test.pdf pytest -m integration
```

The compact model parity and release checks are recorded in [docs/RELEASE_VALIDATION.md](docs/RELEASE_VALIDATION.md).

## Reproducibility Notes

- Input tensor shape: `(12, 1000)` at 100 Hz.
- Short leads are aligned to samples `0:250`; the lead-II rhythm strip spans `0:1000`.
- Demographic input is `[age_in_years, male_indicator]`, where female is `0` and male is `1`.
- The displayed attention map is the final TQN decoder layer's averaged cross-attention. It is descriptive and not a causal explanation.
- The runtime has no synthetic or random prediction mode. Missing or invalid weights produce an explicit error.

## License

Source code is released under the [Apache License 2.0](LICENSE). Model weights are distributed separately under the terms stated in the [model repository](https://huggingface.co/tyy-sjtu/TAAD-ECG).

## Citation

The manuscript is under submission. Use the metadata in [CITATION.cff](CITATION.cff); bibliographic details will be updated after publication.
