from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .semantic import score_tokens

FEATURE_NAMES: Tuple[str, ...] = (
    "asms_peak",
    "asms_late_mean",
    "asms_topk_mean",
    "asms_peak_layer_norm",
)

def compute_mraw(attention_at_t: torch.Tensor, semantic_scores: Sequence[float]) -> torch.Tensor:
    if attention_at_t.dim() != 3:
        raise ValueError(f"attention_at_t must be (L, H, T); got {tuple(attention_at_t.shape)}")
    s = torch.as_tensor(semantic_scores, dtype=torch.float32, device=attention_at_t.device)
    if s.shape[0] != attention_at_t.shape[-1]:
        raise ValueError(f"semantic length {s.shape[0]} != seq_len {attention_at_t.shape[-1]}")
    return (attention_at_t.float() * (1.0 - s)).max(dim=-1).values  # (L, H)


def normalize_mraw(mraw: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor,
                   eps: float = 1e-6) -> torch.Tensor:
    if mraw.shape != mu.shape or mraw.shape != sigma.shape:
        raise ValueError(
            f"shape mismatch mraw={tuple(mraw.shape)} mu={tuple(mu.shape)} sigma={tuple(sigma.shape)}"
        )
    return (mraw - mu) / sigma.clamp_min(eps)


def late_layer_slice(num_layers: int, ratio: float = 1.0 / 3.0) -> slice:
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    n_late = max(1, int(round(num_layers * ratio)))
    return slice(num_layers - n_late, num_layers)


def extract_asm_features(masm: torch.Tensor, topk: int = 10,
                         late_layer_ratio: float = 1.0 / 3.0) -> Dict[str, float]:
    if masm.dim() != 2:
        raise ValueError(f"masm must be (L, H); got {tuple(masm.shape)}")
    L = masm.shape[0]
    sl = late_layer_slice(L, late_layer_ratio)
    late = masm[sl]                            # (L_late, H)
    flat = late.reshape(-1)
    k = max(1, min(int(topk), int(flat.numel())))

    per_layer_peak = late.max(dim=-1).values
    peak_layer = sl.start + int(torch.argmax(per_layer_peak).item())
    denom = max(1, L - 1)

    return {
        "asms_peak":            float(flat.max().item()),
        "asms_late_mean":       float(late.mean().item()),
        "asms_topk_mean":       float(torch.topk(flat, k=k).values.mean().item()),
        "asms_peak_layer_norm": float(peak_layer / denom),
    }


@dataclass
class FeatureResult:
    feature_dict: Dict[str, float]
    feature_vector: np.ndarray
    mraw: torch.Tensor
    masm: Optional[torch.Tensor]
    tokens: List[str]


def extract_features_from_prompt(
    model, tokenizer, prompt: str,
    profile: Optional["ATLASProfile"] = None,  # noqa: F821 (forward ref)
    topk: int = 10,
    late_layer_ratio: float = 1.0 / 3.0,
    max_length: int = 1024,
) -> FeatureResult:
    from .hooks import run_with_attentions

    trace = run_with_attentions(model=model, tokenizer=tokenizer, prompt=prompt,
                                max_length=max_length)
    semantics = score_tokens(trace.tokens)
    mraw = compute_mraw(trace.attentions, semantics)
    if profile is not None:
        masm = normalize_mraw(mraw, profile.mu_lh, profile.sigma_lh)
        feats = extract_asm_features(masm, topk=topk, late_layer_ratio=late_layer_ratio)
    else:
        masm = None
        feats = extract_asm_features(mraw, topk=topk, late_layer_ratio=late_layer_ratio)
    vec = np.asarray([feats[n] for n in FEATURE_NAMES], dtype=np.float64)
    return FeatureResult(feature_dict=feats, feature_vector=vec,
                         mraw=mraw, masm=masm, tokens=trace.tokens)
