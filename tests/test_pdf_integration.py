import os

import pytest

from taad_ecg.pdf import process_ecg_pdf


@pytest.mark.integration
def test_private_vector_pdf_fixture():
    path = os.getenv("TAAD_ECG_TEST_PDF")
    if not path:
        pytest.skip("TAAD_ECG_TEST_PDF is not configured.")
    result = process_ecg_pdf(path)
    assert result["success"], result["error_msg"]
    assert result["signal"].shape == (12, 1000)
    assert result["signal_display"].shape == (12, 1000)
    assert set(result["metadata"]).isdisjoint(
        {"patient_name", "patient_id", "record_date", "raw_text"}
    )

