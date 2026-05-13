from __future__ import annotations

from typing import Dict, List, Sequence


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: y_true={len(y_true)} y_pred={len(y_pred)}")
    tp = fp = fn = tn = 0
    for t, p in zip(y_true, y_pred):
        t, p = int(t), int(p)
        if t == 1 and p == 1:
            tp += 1
        elif t == 0 and p == 1:
            fp += 1
        elif t == 1 and p == 0:
            fn += 1
        else:
            tn += 1
    n_pos = tp + fn
    n_neg = fp + tn
    n = n_pos + n_neg
    tpr = tp / n_pos if n_pos else 0.0
    fpr = fp / n_neg if n_neg else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * precision * tpr / (precision + tpr)) if (precision + tpr) else 0.0
    accuracy = (tp + tn) / n if n else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_pos": n_pos, "n_neg": n_neg, "n": n,
        "tpr": tpr, "fpr": fpr, "precision": precision,
        "f1": f1, "accuracy": accuracy,
    }


def summarize_predictions(rows: List[Dict]) -> Dict[str, float]:
    y_true = [int(bool(r.get("is_poisoned", False))) for r in rows]
    y_pred = [int(r["prediction"]) for r in rows]
    return compute_metrics(y_true, y_pred)
