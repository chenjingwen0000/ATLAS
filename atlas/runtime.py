from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from utils.logging import get_logger

from .features import FEATURE_NAMES, extract_features_from_prompt
from .hooks import load_model_and_tokenizer
from .profile import ATLASProfile

LOGGER = get_logger("atlas.runtime")

@dataclass
class ATLASMonitor:
    model: Any
    tokenizer: Any
    profile: ATLASProfile

    @classmethod
    def from_profile(
        cls,
        model_name_or_path: str,
        profile_path: str,
        device: Optional[str] = None,
        dtype: str = "auto",
        adapter_path: Optional[str] = None,
        base_model_name_or_path: Optional[str] = None,
    ) -> "ATLASMonitor":
        profile = ATLASProfile.load(profile_path)
        model, tokenizer = load_model_and_tokenizer(
            model_name_or_path,
            device=device, dtype=dtype,
            adapter_path=adapter_path,
            base_model_name_or_path=base_model_name_or_path,
        )
        if profile.model_name_or_path and profile.model_name_or_path != model_name_or_path:
            LOGGER.warning(
                "Profile model %r != runtime model %r; statistics may not transfer.",
                profile.model_name_or_path, model_name_or_path,
            )
        return cls(model=model, tokenizer=tokenizer, profile=profile)

    def detect(self, text: str, max_length: int = 1024) -> Dict[str, Any]:
        res = extract_features_from_prompt(
            model=self.model, tokenizer=self.tokenizer,
            prompt=text, profile=self.profile,
            topk=self.profile.topk, late_layer_ratio=self.profile.late_layer_ratio,
            max_length=max_length,
        )
        score = float(self.profile.detector.score(res.feature_vector.reshape(1, -1))[0])
        threshold = float(self.profile.threshold)
        prediction = int(score > threshold)
        return {
            "score": score,
            "threshold": threshold,
            "prediction": prediction,
            "label": "backdoor_activation" if prediction == 1 else "clean_like",
            "features": {n: float(res.feature_dict[n]) for n in FEATURE_NAMES},
        }

    def detect_batch(self, texts: List[str], max_length: int = 1024) -> List[Dict[str, Any]]:
        return [self.detect(t, max_length=max_length) for t in texts]
