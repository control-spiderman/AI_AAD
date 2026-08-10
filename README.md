# TAAD-ECG

This repository contains the inference code and model release accompanying the manuscript **"An AI-enabled electrocardiographic warning signal for acute type A aortic dissection at chest-pain triage."** The implementation reconstructs a 12-lead waveform from a supported vector ECG PDF and returns the raw model score, a prespecified score tier, and the final cross-attention map.

An [online demonstration](https://huggingface.co/spaces/tyy-sjtu/TAAD-ECG-Demo) and the [model weights](https://huggingface.co/tyy-sjtu/TAAD-ECG) are available on Hugging Face.

## Installation

Python 3.10 or later is required.

```bash
git clone https://github.com/control-spiderman/AI_AAD.git
cd AI_AAD
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

The model bundle is downloaded from Hugging Face when it is first used. A local bundle can be specified with:

```bash
export TAAD_ECG_BUNDLE=/absolute/path/to/taad_ecg_inference.pt
```

## Inference

Run inference on a de-identified ECG PDF:

```bash
python scripts/predict_pdf.py deidentified_ecg.pdf
```

If age or sex cannot be read from the PDF, provide them explicitly:

```bash
python scripts/predict_pdf.py deidentified_ecg.pdf --age 62 --sex female
```

To run the web interface locally:

```bash
python app.py
```

The interface is then available at `http://127.0.0.1:7860`.

## Input and output

The PDF parser supports the vector 4 x 3 layout with a lead-II rhythm strip used in the study. Scanned PDFs and other layouts are not supported. The extracted model input has 12 leads and 1,000 samples at 100 Hz. Age and sex are also required by the model.

The scalar output is not a calibrated disease probability. The score tiers fixed on the development-centre validation set are:

- Low: score below `0.0462`.
- Intermediate: score from `0.0462` to below `0.4275`.
- High: score at or above `0.4275`.

The displayed attention map is averaged from the final text-query decoder layer. It is descriptive and should not be interpreted as a causal explanation.

## Model bundle

The trained text query is fixed for inference. The public bundle therefore stores its final 512-dimensional representation and omits the runtime text encoder. It contains the ECG backbone, text-query network, fixed query representation, and release metadata. The export procedure is provided in `scripts/export_inference_bundle.py`.

## Tests

```bash
python -m pytest -m "not integration"
```

The parser integration test accepts a private, de-identified fixture without adding it to the repository:

```bash
TAAD_ECG_TEST_PDF=/absolute/path/to/test.pdf python -m pytest -m integration
```

Model parity and release checks are recorded in [docs/RELEASE_VALIDATION.md](docs/RELEASE_VALIDATION.md).

## Use and limitations

This release is intended for research and external validation. It is not a medical device and must not be used to diagnose or exclude aortic dissection or to determine imaging or treatment. Performance may differ across ECG systems, PDF layouts, populations, and clinical settings.

No clinical data or patient records are included in this repository. Do not upload identifiable records to the public demonstration. The hosted application does not maintain a database and deletes its uploaded PDF cache file after each inference request.

## Citation

The manuscript is under submission. Citation metadata are provided in [CITATION.cff](CITATION.cff) and will be updated after publication.

## License

The source code is released under the [Apache License 2.0](LICENSE). Model weights are distributed separately under the terms stated in the [model repository](https://huggingface.co/tyy-sjtu/TAAD-ECG).
