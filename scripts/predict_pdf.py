#!/usr/bin/env python3
"""Run TAAD-ECG inference for one supported vector ECG PDF."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from taad_ecg.pdf import process_ecg_pdf
from taad_ecg.predictor import TAADPredictor


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--age", type=float)
    parser.add_argument("--sex", choices=["female", "male"])
    parser.add_argument("--bundle", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    parsed = process_ecg_pdf(str(args.pdf))
    if not parsed["success"]:
        raise RuntimeError(parsed["error_msg"])
    age = args.age if args.age is not None else parsed["metadata"].get("age")
    if age is None:
        raise ValueError("Age is missing; provide --age.")
    if args.sex:
        male = args.sex == "male"
    elif parsed["metadata"].get("gender") in {"男", "女"}:
        male = parsed["metadata"]["gender"] == "男"
    else:
        raise ValueError("Sex is missing; provide --sex.")
    result = TAADPredictor(bundle_path=args.bundle).predict(
        parsed["signal"], age=age, male=male
    )
    print(json.dumps({"score": result["score"], "tier": result["tier"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

