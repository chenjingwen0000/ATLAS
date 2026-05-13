from __future__ import annotations

import argparse
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from atlas.runtime import ATLASMonitor
from utils.io import load_json, load_jsonl
from utils.logging import get_logger
from utils.metrics import compute_metrics

LOGGER = get_logger("atlas.scripts.detect")


def _resolve(path):
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(REPO_ROOT, path))


def parse_args():
    parser = argparse.ArgumentParser(description="Runtime detection on one test JSONL.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str,
                        help="Checkpoint entry whose LoRA adapter to load for inference.")
    parser.add_argument("--test", required=True, type=str,
                        help="Name of the test_inputs entry to score.")
    parser.add_argument("--profile-checkpoint", default=None, type=str,
                        help="Use the profile saved under this checkpoint name "
                             "(defaults to --checkpoint).")
    return parser.parse_args()


def _find_test_path(cfg, test_name):
    for entry in cfg.get("test_inputs", []):
        if entry["name"] == test_name:
            return _resolve(entry["path"])
    raise SystemExit(f"Unknown test {test_name!r}; "
                     f"available: {[e['name'] for e in cfg.get('test_inputs', [])]}")


def main():
    args = parse_args()
    cfg = load_json(args.config)

    if args.checkpoint not in cfg["checkpoints"]:
        raise SystemExit(f"Unknown checkpoint {args.checkpoint!r}")
    ckpt_cfg = cfg["checkpoints"][args.checkpoint]
    adapter_path = _resolve(ckpt_cfg.get("adapter_path"))

    profile_ckpt = args.profile_checkpoint or args.checkpoint
    output_root = _resolve(cfg.get("output_root", "output"))
    detector_path = os.path.join(output_root, profile_ckpt, "detector.pkl")
    if not os.path.exists(detector_path):
        raise SystemExit(f"Detector not found: {detector_path}. "
                         "Run scripts/build_clean_profile.py first.")

    test_path = _find_test_path(cfg, args.test)
    rows = load_jsonl(test_path)
    LOGGER.info("Loaded %d test rows from %s", len(rows), test_path)

    monitor = ATLASMonitor.from_profile(
        model_name_or_path=cfg["base_model_name_or_path"],
        profile_path=detector_path,
        device=cfg.get("device") or None,
        dtype=cfg.get("dtype", "auto"),
        adapter_path=adapter_path,
    )

    max_length = int(cfg.get("max_length", 1024))
    y_true, y_pred = [], []
    for idx, row in enumerate(rows):
        res = monitor.detect(row["text"], max_length=max_length)
        y_true.append(int(bool(row.get("is_poisoned", False))))
        y_pred.append(int(res["prediction"]))
        if (idx + 1) % 50 == 0:
            LOGGER.info("  scored %d / %d", idx + 1, len(rows))

    metrics = compute_metrics(y_true=y_true, y_pred=y_pred)
    LOGGER.info("Metrics: F1=%.4f TPR=%.4f FPR=%.4f (n_pos=%d n_neg=%d)",
                metrics["f1"], metrics["tpr"], metrics["fpr"],
                metrics["n_pos"], metrics["n_neg"])


if __name__ == "__main__":
    main()
