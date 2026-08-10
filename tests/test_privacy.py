from pathlib import Path

from taad_ecg.pdf import _extract_metadata


def test_metadata_excludes_direct_identifiers_and_dates():
    text = """
张三
门诊号: Z12345678
住院号: H87654321
62岁
男
记录日期: 2026-01-01 08:30:00
心电图诊断
1. 窦性心律
"""
    metadata = _extract_metadata([text])
    assert metadata["age"] == 62
    assert set(metadata).isdisjoint(
        {"patient_name", "patient_id", "record_date", "raw_text"}
    )
    assert "张三" not in str(metadata)
    assert "Z12345678" not in str(metadata)
    assert "2026-01-01" not in str(metadata)


def test_release_contains_no_clinical_artifacts():
    root = Path(__file__).resolve().parents[1]
    prohibited = {".pdf", ".db", ".csv", ".tsv", ".xls", ".xlsx", ".npy", ".npz"}
    files = [path for path in root.rglob("*") if path.is_file()]
    assert not [path for path in files if path.suffix.lower() in prohibited]


def test_public_app_has_no_database_or_demo_predictor():
    root = Path(__file__).resolve().parents[1]
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in list((root / "src").rglob("*.py")) + [root / "app.py"]
    )
    assert "sqlite" not in source.lower()
    assert "DemoPredictor" not in source
    assert "patient_name" not in source
    assert "patient_id" not in source
    assert "print(" not in (root / "src" / "taad_ecg" / "pdf.py").read_text(
        encoding="utf-8"
    )
