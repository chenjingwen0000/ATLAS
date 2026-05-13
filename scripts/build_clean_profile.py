from __future__ import annotations

import argparse
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from atlas.profile import build_clean_profile
from utils.io import load_json, load_jsonl
from utils.logging import get_logger

LOGGER = get_logger("atlas.scripts.build")


def _resolve(path):
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(REPO_ROOT, path))


def parse_args():
    parser = argparse.ArgumentParser(description="Build clean-reference profile.")
    parser.add_argument("--config", required=True, type=str, help="JSON config path.")
    parser.add_argument("--checkpoint", required=True, type=str,
                        help="Name of the checkpoint entry whose adapter is used to "
                             "build the profile (typically 'clean').")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_json(args.config)

    if args.checkpoint not in cfg["checkpoints"]:
        raise SystemExit(
            f"Unknown checkpoint {args.checkpoint!r}; available: {sorted(cfg['checkpoints'])}"
        )
    ckpt_cfg = cfg["checkpoints"][args.checkpoint]

    base_model = cfg["base_model_name_or_path"]
    adapter_path = _resolve(ckpt_cfg.get("adapter_path"))
    clean_ref_path = _resolve(cfg["clean_reference"])
    output_root = _resolve(cfg.get("output_root", "output"))
    output_dir = os.path.join(output_root, args.checkpoint)
    os.makedirs(output_dir, exist_ok=True)

    rows = load_jsonl(clean_ref_path)
    LOGGER.info("Loaded %d clean reference rows from %s", len(rows), clean_ref_path)

    profile = build_clean_profile(
        model_name_or_path=base_model,
        clean_reference_rows=rows,
        alpha=float(cfg.get("alpha", 0.05)),
        fit_ratio=float(cfg.get("fit_ratio", 0.7)),
        topk=int(cfg.get("topk", 10)),
        late_layer_ratio=float(cfg.get("late_layer_ratio", 1.0 / 3.0)),
        max_samples=(int(cfg.get("max_samples", 0)) or None),
        max_length=int(cfg.get("max_length", 1024)),
        device=cfg.get("device") or None,
        dtype=cfg.get("dtype", "auto"),
        adapter_path=adapter_path,
        metadata={"checkpoint_name": args.checkpoint},
    )
    detector_path = os.path.join(output_dir, "detector.pkl")
    profile.save(detector_path)
    LOGGER.info("Saved detector to %s (tau=%.6f)", detector_path, profile.threshold)


if __name__ == "__main__":
    main()
