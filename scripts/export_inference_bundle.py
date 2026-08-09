#!/usr/bin/env python3
"""Export the trained checkpoint without the runtime text encoder."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

DEFAULT_QUERY = "该胸痛患者疑似主动脉夹层"


class TextEncoder(nn.Module):
    """Checkpoint-compatible text encoder used only during bundle export."""

    def __init__(self, model_path: Path):
        super().__init__()
        self.bert_model = AutoModel.from_pretrained(
            str(model_path), local_files_only=True
        )

    def encode_text(self, tokens: dict[str, torch.Tensor]) -> torch.Tensor:
        output = self.bert_model(
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
        )[0]
        mask = tokens["attention_mask"].unsqueeze(-1).expand(output.size()).float()
        return torch.sum(output * mask, dim=1) / torch.clamp(mask.sum(1), min=1e-9)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _infer_tqn_layers(state_dict: dict[str, torch.Tensor]) -> int:
    indices = {
        int(key.split(".")[2])
        for key in state_dict
        if key.startswith("decoder.layers.") and key.split(".")[2].isdigit()
    }
    if not indices:
        raise ValueError("Could not infer TQN decoder depth from checkpoint.")
    return max(indices) + 1


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--query", default=DEFAULT_QUERY)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    required = {"ecg_model", "tqn_model", "text_model", "text_embed_mlp"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Source checkpoint is missing: {sorted(missing)}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.text_model), local_files_only=True
    )
    text_encoder = TextEncoder(args.text_model).to(device)
    bert_state = {
        key.removeprefix("bert_model."): value
        for key, value in checkpoint["text_model"].items()
        if key.startswith("bert_model.")
    }
    incompatible = text_encoder.bert_model.load_state_dict(bert_state, strict=False)
    allowed_position_keys = {"embeddings.position_ids"}
    missing = set(incompatible.missing_keys) - allowed_position_keys
    unexpected = set(incompatible.unexpected_keys) - allowed_position_keys
    if missing or unexpected:
        raise RuntimeError(
            "BERT checkpoint mismatch: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    text_encoder.eval()

    text_projection = nn.Sequential(
        nn.Linear(1024, 1024),
        nn.GELU(),
        nn.Linear(1024, 512),
        nn.GELU(),
        nn.Linear(512, 512),
    ).to(device)
    text_projection.load_state_dict(checkpoint["text_embed_mlp"], strict=True)
    text_projection.eval()

    tokens = tokenizer(
        [args.query],
        add_special_tokens=True,
        max_length=256,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        label_feat = text_projection(text_encoder.encode_text(tokens)).cpu()

    tqn_layers = _infer_tqn_layers(checkpoint["tqn_model"])
    bundle = {
        "format_version": 1,
        "ecg_model": {
            key: value.detach().cpu() for key, value in checkpoint["ecg_model"].items()
        },
        "tqn_model": {
            key: value.detach().cpu() for key, value in checkpoint["tqn_model"].items()
        },
        "label_feat": label_feat,
        "metadata": {
            "architecture": "ECGBackboneForXAttn+TQN",
            "tqn_num_layers": tqn_layers,
            "text_query": args.query,
            "score_thresholds": {"low": 0.0462, "high": 0.4275},
            "source_checkpoint_sha256": _sha256(args.checkpoint),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.output)

    verified = torch.load(args.output, map_location="cpu", weights_only=True)
    if tuple(verified["label_feat"].shape) != (1, 512):
        raise RuntimeError("Exported label feature has an invalid shape.")
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1024**2:.1f} MiB)")
    print(f"TQN layers: {tqn_layers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
