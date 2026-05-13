from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from utils.io import load_pickle, save_pickle
from utils.logging import get_logger

from .detector import TrainedDetector, train_detector
from .features import (
    FEATURE_NAMES,
    compute_mraw,
    extract_asm_features,
    normalize_mraw,
)
from .semantic import score_tokens

LOGGER = get_logger("atlas.profile")

@dataclass
class ATLASProfile:
    model_name_or_path: str
    mu_lh: torch.Tensor                       # (L, H)
    sigma_lh: torch.Tensor                    # (L, H)
    detector: TrainedDetector
    threshold: float
    alpha: float
    late_layer_ratio: float
    topk: int
    feature_names: Tuple[str, ...] = FEATURE_NAMES
    metadata: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: str) -> None:
        save_pickle(path, self)

    @classmethod
    def load(cls, path: str) -> "ATLASProfile":
        obj = load_pickle(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj

    def summary(self) -> Dict[str, Any]:
        return {
            "model_name_or_path": self.model_name_or_path,
            "alpha": self.alpha,
            "late_layer_ratio": self.late_layer_ratio,
            "topk": self.topk,
            "threshold": self.threshold,
            "feature_names": list(self.feature_names),
            "num_layers": int(self.mu_lh.shape[0]),
            "num_heads": int(self.mu_lh.shape[1]),
            "metadata": dict(self.metadata),
        }


def _stable_fraction(*parts: object) -> float:
    raw = "::".join(str(p) for p in parts)
    return int(hashlib.md5(raw.encode("utf-8")).hexdigest()[:8], 16) / float(16 ** 8)


def split_clean_reference(rows: List[Dict[str, Any]], fit_ratio: float = 0.7,
                          seed_key: str = "atlas_clean_split"
                          ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not 0.0 < fit_ratio < 1.0:
        raise ValueError(f"fit_ratio must be in (0, 1); got {fit_ratio}")
    fit_rows, cal_rows = [], []
    for idx, row in enumerate(rows):
        key = row.get("id", idx)
        (fit_rows if _stable_fraction(seed_key, key) < fit_ratio else cal_rows).append(row)
    if not fit_rows or not cal_rows:
        raise ValueError("Empty fit or calibration split.")
    return fit_rows, cal_rows


def _collect_mraw(model, tokenizer, rows: List[Dict[str, Any]],
                  max_length: int) -> List[torch.Tensor]:
    from .hooks import run_with_attentions

    out: List[torch.Tensor] = []
    for idx, row in enumerate(rows):
        text = row.get("text")
        if text is None:
            raise KeyError(f"Row {idx} has no 'text' field: {row}")
        trace = run_with_attentions(model=model, tokenizer=tokenizer, prompt=text,
                                    max_length=max_length)
        s = score_tokens(trace.tokens)
        out.append(compute_mraw(trace.attentions, s))
        if (idx + 1) % 50 == 0:
            LOGGER.info("  collected M_raw on %d / %d rows", idx + 1, len(rows))
    return out


def _estimate_stats(mraws: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    if not mraws:
        raise ValueError("No M_raw tensors to estimate stats from.")
    stack = torch.stack(mraws, dim=0)
    mu = stack.mean(dim=0)
    sigma = stack.std(dim=0, unbiased=False).clamp_min(1e-5)
    return mu, sigma


def _features_from_mraws(mraws: List[torch.Tensor], mu: torch.Tensor, sigma: torch.Tensor,
                         topk: int, late_layer_ratio: float) -> np.ndarray:
    rows = []
    for mraw in mraws:
        feats = extract_asm_features(
            normalize_mraw(mraw, mu, sigma),
            topk=topk, late_layer_ratio=late_layer_ratio,
        )
        rows.append(np.asarray([feats[n] for n in FEATURE_NAMES], dtype=np.float64))
    return np.stack(rows, axis=0)


def build_clean_profile(
    model_name_or_path: str,
    clean_reference_rows: List[Dict[str, Any]],
    *,
    alpha: float = 0.05,
    fit_ratio: float = 0.7,
    topk: int = 10,
    late_layer_ratio: float = 1.0 / 3.0,
    max_samples: Optional[int] = None,
    max_length: int = 1024,
    device: Optional[str] = None,
    dtype: str = "auto",
    adapter_path: Optional[str] = None,
    base_model_name_or_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> ATLASProfile:
    from .hooks import load_model_and_tokenizer

    if max_samples and max_samples > 0:
        clean_reference_rows = clean_reference_rows[:max_samples]
    LOGGER.info("Building clean profile from %d examples.", len(clean_reference_rows))
    fit_rows, cal_rows = split_clean_reference(clean_reference_rows, fit_ratio=fit_ratio)
    LOGGER.info("Split: D_fit=%d, D_cal=%d", len(fit_rows), len(cal_rows))

    model, tokenizer = load_model_and_tokenizer(
        model_name_or_path,
        device=device, dtype=dtype,
        adapter_path=adapter_path,
        base_model_name_or_path=base_model_name_or_path,
    )
    try:
        LOGGER.info("Collecting M_raw on D_fit (%d rows) ...", len(fit_rows))
        fit_mraws = _collect_mraw(model, tokenizer, fit_rows, max_length=max_length)
        mu_lh, sigma_lh = _estimate_stats(fit_mraws)
        LOGGER.info("Estimated mu/sigma shape = %s", tuple(mu_lh.shape))

        fit_features = _features_from_mraws(fit_mraws, mu_lh, sigma_lh,
                                            topk=topk, late_layer_ratio=late_layer_ratio)
        detector = train_detector(fit_features)
        LOGGER.info("Trained IsolationForest on %d D_fit feature vectors.", fit_features.shape[0])

        LOGGER.info("Collecting M_raw on D_cal (%d rows) ...", len(cal_rows))
        cal_mraws = _collect_mraw(model, tokenizer, cal_rows, max_length=max_length)
        cal_features = _features_from_mraws(cal_mraws, mu_lh, sigma_lh,
                                            topk=topk, late_layer_ratio=late_layer_ratio)
        threshold = detector.calibrate(cal_features, alpha=alpha)
        LOGGER.info("Calibrated threshold tau = %.4f at alpha = %.3f", threshold, alpha)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return ATLASProfile(
        model_name_or_path=model_name_or_path,
        mu_lh=mu_lh.cpu(),
        sigma_lh=sigma_lh.cpu(),
        detector=detector,
        threshold=threshold,
        alpha=float(alpha),
        late_layer_ratio=float(late_layer_ratio),
        topk=int(topk),
        feature_names=FEATURE_NAMES,
        metadata={
            "fit_size": len(fit_rows),
            "cal_size": len(cal_rows),
            "max_length": int(max_length),
            "adapter_path": adapter_path,
            "base_model_name_or_path": base_model_name_or_path,
            **(metadata or {}),
        },
    )
