"""Inference-only TAAD-ECG predictor with no synthetic fallback path."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from .model import ECGBackboneForXAttn
from .risk import HIGH_THRESHOLD, LOW_THRESHOLD, classify_score
from .tqn import TQNModel

DEFAULT_MODEL_REPO = "tyy-sjtu/TAAD-ECG"
DEFAULT_BUNDLE_NAME = "taad_ecg_inference.pt"
BUNDLE_FORMAT_VERSION = 1


def _infer_tqn_layers(state_dict: dict[str, torch.Tensor]) -> int:
    indices = {
        int(key.split(".")[2])
        for key in state_dict
        if key.startswith("decoder.layers.") and key.split(".")[2].isdigit()
    }
    if not indices:
        raise ValueError("TQN state dictionary contains no decoder layers.")
    return max(indices) + 1


class TAADPredictor:
    """Load the compact public bundle and run deterministic inference."""

    def __init__(
        self,
        bundle_path: str | os.PathLike[str] | None = None,
        model_repo: str = DEFAULT_MODEL_REPO,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(device or os.getenv("TAAD_ECG_DEVICE", "cpu"))
        self.bundle_path = self._resolve_bundle(bundle_path, model_repo)
        bundle = torch.load(
            self.bundle_path,
            map_location="cpu",
            weights_only=True,
        )
        self._validate_bundle(bundle)

        ecg_state = bundle["ecg_model"]
        tqn_state = bundle["tqn_model"]
        num_layers = int(
            bundle.get("metadata", {}).get(
                "tqn_num_layers", _infer_tqn_layers(tqn_state)
            )
        )

        self.ecg_model = ECGBackboneForXAttn().to(self.device).eval()
        with torch.no_grad():
            self.ecg_model(
                torch.zeros(1, 12, 1000, device=self.device),
                age=torch.zeros(1, 2, device=self.device),
            )
        self.ecg_model.load_state_dict(ecg_state, strict=True)
        self.ecg_model.eval()

        self.tqn_model = TQNModel(embed_dim=512, num_layers=num_layers)
        self.tqn_model.load_state_dict(tqn_state, strict=True)
        self.tqn_model.to(self.device).eval()

        label_feat = bundle["label_feat"].detach().float()
        if tuple(label_feat.shape) != (1, 512):
            raise ValueError(
                f"Expected label_feat shape (1, 512), got {tuple(label_feat.shape)}."
            )
        self.label_feat = label_feat.to(self.device)
        self.metadata = dict(bundle.get("metadata", {}))

    @staticmethod
    def _resolve_bundle(
        bundle_path: str | os.PathLike[str] | None,
        model_repo: str,
    ) -> str:
        configured = bundle_path or os.getenv("TAAD_ECG_BUNDLE")
        if configured:
            path = Path(configured).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Model bundle not found: {path}")
            return str(path)
        return hf_hub_download(repo_id=model_repo, filename=DEFAULT_BUNDLE_NAME)

    @staticmethod
    def _validate_bundle(bundle: Any) -> None:
        if not isinstance(bundle, dict):
            raise ValueError("Model bundle must be a dictionary.")
        required = {"format_version", "ecg_model", "tqn_model", "label_feat"}
        missing = required.difference(bundle)
        if missing:
            raise ValueError(f"Model bundle is missing: {sorted(missing)}")
        if int(bundle["format_version"]) != BUNDLE_FORMAT_VERSION:
            raise ValueError("Unsupported model bundle format version.")
        metadata = bundle.get("metadata", {})
        thresholds = metadata.get("score_thresholds", {})
        if thresholds:
            if not np.isclose(float(thresholds.get("low")), LOW_THRESHOLD):
                raise ValueError("Bundle low threshold does not match the release.")
            if not np.isclose(float(thresholds.get("high")), HIGH_THRESHOLD):
                raise ValueError("Bundle high threshold does not match the release.")

    def predict(
        self,
        signal_12lead: np.ndarray,
        age: float,
        male: bool,
    ) -> dict[str, Any]:
        signal = np.asarray(signal_12lead, dtype=np.float32)
        if signal.shape != (12, 1000):
            raise ValueError(f"Expected signal shape (12, 1000), got {signal.shape}.")
        if not np.isfinite(signal).all():
            raise ValueError("ECG signal contains non-finite values.")
        age = float(age)
        if not 0.0 <= age <= 120.0:
            raise ValueError("Age must be between 0 and 120 years.")

        signal_tensor = torch.from_numpy(signal).unsqueeze(0).to(self.device)
        demographic = torch.tensor(
            [[age, 1.0 if male else 0.0]],
            dtype=torch.float32,
            device=self.device,
        )

        with torch.inference_mode():
            ecg_features, _ = self.ecg_model(
                signal_tensor,
                age=demographic,
                return_features=True,
            )
            logits, attention = self.tqn_model(
                ecg_features.transpose(1, 2),
                self.label_feat,
                return_attention=True,
            )
            score = float(F.softmax(logits, dim=-1)[0, 0, 1].cpu())
            temporal_attention = attention[0, 0].float()
            temporal_attention = F.interpolate(
                temporal_attention[None, None, :],
                size=1000,
                mode="linear",
                align_corners=False,
            )[0, 0]
            minimum = temporal_attention.min()
            maximum = temporal_attention.max()
            temporal_attention = (
                (temporal_attention - minimum) / (maximum - minimum + 1e-8)
            )

        tier = classify_score(score)
        return {
            "score": score,
            "tier": tier.to_dict(),
            "attention": temporal_attention.cpu().numpy(),
        }

