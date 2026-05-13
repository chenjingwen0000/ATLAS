from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.ensemble import IsolationForest


@dataclass
class TrainedDetector:
    model: IsolationForest = field(repr=False)
    mean: np.ndarray
    scale: np.ndarray
    threshold: Optional[float] = None
    alpha: Optional[float] = None

    def score(self, features: np.ndarray) -> np.ndarray:
        if features.ndim == 1:
            features = features.reshape(1, -1)
        normed = (features - self.mean) / self.scale
        return -self.model.score_samples(normed)

    def calibrate(self, calibration_features: np.ndarray, alpha: float = 0.05) -> float:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1); got {alpha}")
        scores = self.score(calibration_features)
        self.threshold = float(np.quantile(scores, 1.0 - alpha))
        self.alpha = float(alpha)
        return self.threshold

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("Detector has no threshold; call calibrate() first.")
        return (self.score(features) > self.threshold).astype(np.int64)


def train_detector(features: np.ndarray,
                   n_estimators: int = 200,
                   random_state: int = 0) -> TrainedDetector:
    if features.ndim != 2:
        raise ValueError(f"features must be 2-D; got shape {features.shape}")
    mean = features.mean(axis=0)
    scale = features.std(axis=0, ddof=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    normed = (features - mean) / scale
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=min(256, normed.shape[0]),
        contamination="auto",
        random_state=random_state,
    )
    model.fit(normed)
    return TrainedDetector(model=model, mean=mean, scale=scale)
