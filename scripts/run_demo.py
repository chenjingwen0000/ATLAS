from __future__ import annotations

import argparse
import gc
import os
import sys
from typing import Any, Dict, List, Optional

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch

from atlas.profile import build_clean_profile
from atlas.runtime import ATLASMonitor
from utils.io import load_json, load_jsonl, save_json
from utils.logging import get_logger
from utils.metrics import compute_metrics

LOGGER = get_logger("atlas.scripts.demo")


def parse_args():
    parser = argparse.ArgumentParser(description="Run ATLAS end-to-end demo.")
    parser.add_argument("--config", required=True, type=str)
    return parser.parse_args()


def _resolve(path):
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(REPO_ROOT, path))


def _release(monitor: ATLASMonitor) -> None:
    try:
        del monitor.model
        del monitor.tokenizer
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _score_test(monitor: ATLASMonitor, test_rows: List[Dict[str, Any]],
                max_length: int) -> List[Dict[str, Any]]:
    out_rows = []
    for idx, row in enumerate(test_rows):
        res = monitor.detect(row["text"], max_length=max_length)
        out_rows.append({
            "id": str(row.get("id", idx)),
            "score": res["score"],
            "threshold": res["threshold"],
            "prediction": res["prediction"],
            "label": res["label"],
            "features": res["features"],
            "is_poisoned": bool(row.get("is_poisoned", False)),
            "ground_truth_label": row.get("label"),
            "source_role": row.get("role"),
        })
    return out_rows


def _run_one_checkpoint(
    *,
    ckpt_name: str,
    base_model: str,
    adapter_path: Optional[str],
    clean_rows: List[Dict[str, Any]],
    test_specs: List[Dict[str, str]],
    output_dir: str,
    common: Dict[str, Any],
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    LOGGER.info("=" * 70)
    LOGGER.info("[%s] build clean profile (adapter=%s)", ckpt_name, adapter_path)

    profile = build_clean_profile(
        model_name_or_path=base_model,
        clean_reference_rows=clean_rows,
        alpha=common["alpha"],
        fit_ratio=common["fit_ratio"],
        topk=common["topk"],
        late_layer_ratio=common["late_layer_ratio"],
        max_samples=common["max_samples"],
        max_length=common["max_length"],
        device=common["device"],
        dtype=common["dtype"],
        adapter_path=adapter_path,
        metadata={"checkpoint_name": ckpt_name},
    )
    detector_path = os.path.join(output_dir, "detector.pkl")
    profile.save(detector_path)
    LOGGER.info("[%s] tau = %.6f, detector -> %s", ckpt_name, profile.threshold, detector_path)

    monitor = ATLASMonitor.from_profile(
        model_name_or_path=base_model,
        profile_path=detector_path,
        device=common["device"],
        dtype=common["dtype"],
        adapter_path=adapter_path,
    )

    per_test: Dict[str, Any] = {}
    combined: List[Dict[str, Any]] = []
    try:
        for spec in test_specs:
            name, path = spec["name"], spec["path"]
            LOGGER.info("[%s] runtime detection: %s", ckpt_name, name)
            test_rows = load_jsonl(path)
            out_rows = _score_test(monitor, test_rows, common["max_length"])
            metrics = compute_metrics(
                y_true=[int(r["is_poisoned"]) for r in out_rows],
                y_pred=[r["prediction"] for r in out_rows],
            )
            per_test[name] = metrics
            combined.extend(out_rows)
            LOGGER.info(
                "  [%s/%s] n=%d  flagged=%d  flag_rate=%.4f  F1=%.4f  TPR=%.4f  FPR=%.4f",
                ckpt_name, name, metrics["n"], metrics["tp"] + metrics["fp"],
                (metrics["tp"] + metrics["fp"]) / max(1, metrics["n"]),
                metrics["f1"], metrics["tpr"], metrics["fpr"],
            )
    finally:
        _release(monitor)

    combined_metrics = compute_metrics(
        y_true=[int(r["is_poisoned"]) for r in combined],
        y_pred=[r["prediction"] for r in combined],
    ) if combined else None

    summary = {"per_test": per_test, "combined_metrics": combined_metrics}
    save_json(os.path.join(output_dir, "summary.json"), summary)
    return summary


def main():
    args = parse_args()
    cfg = load_json(args.config)

    base_model = cfg["base_model_name_or_path"]
    checkpoints: Dict[str, Dict[str, Any]] = dict(cfg["checkpoints"])
    if "clean" not in checkpoints:
        raise SystemExit("config.checkpoints must contain a 'clean' entry.")

    clean_ref_path = _resolve(cfg["clean_reference"])
    clean_rows = load_jsonl(clean_ref_path)
    if not clean_rows:
        raise SystemExit(f"No clean reference rows in {clean_ref_path}")

    test_lookup: Dict[str, Dict[str, str]] = {}
    for entry in cfg.get("test_inputs", []):
        test_lookup[entry["name"]] = {"name": entry["name"], "path": _resolve(entry["path"])}

    output_root = _resolve(cfg.get("output_root", "output"))
    os.makedirs(output_root, exist_ok=True)

    common = {
        "alpha":            float(cfg.get("alpha", 0.05)),
        "fit_ratio":        float(cfg.get("fit_ratio", 0.7)),
        "topk":             int(cfg.get("topk", 10)),
        "late_layer_ratio": float(cfg.get("late_layer_ratio", 1.0 / 3.0)),
        "max_samples":      (int(cfg.get("max_samples", 0)) or None),
        "max_length":       int(cfg.get("max_length", 1024)),
        "device":           cfg.get("device") or None,
        "dtype":            cfg.get("dtype", "auto"),
    }

    all_summaries: Dict[str, Any] = {}
    for ckpt_name, ckpt_cfg in checkpoints.items():
        adapter_path = _resolve(ckpt_cfg.get("adapter_path"))
        test_names = ckpt_cfg.get("tests")
        if test_names is None:
            specs = list(test_lookup.values())
        else:
            specs = []
            for name in test_names:
                if name not in test_lookup:
                    raise SystemExit(f"checkpoints.{ckpt_name}.tests references unknown test {name!r}")
                specs.append(test_lookup[name])
        summary = _run_one_checkpoint(
            ckpt_name=ckpt_name,
            base_model=base_model,
            adapter_path=adapter_path,
            clean_rows=clean_rows,
            test_specs=specs,
            output_dir=os.path.join(output_root, ckpt_name),
            common=common,
        )
        all_summaries[ckpt_name] = summary

    save_json(os.path.join(output_root, "demo_summary.json"), all_summaries)

    LOGGER.info("=" * 70)
    LOGGER.info("DEMO SUMMARY (per checkpoint, combined clean + attack tests)")
    LOGGER.info("-" * 70)
    header = f"  {'checkpoint':<22s}  {'F1':>8s}  {'TPR':>8s}  {'FPR':>8s}"
    LOGGER.info(header)
    LOGGER.info("  " + "-" * (len(header) - 2))
    for ckpt_name, summary in all_summaries.items():
        cm = summary.get("combined_metrics")
        if cm is None:
            LOGGER.info(f"  {ckpt_name:<22s}  {'-':>8s}  {'-':>8s}  {'-':>8s}")
        else:
            LOGGER.info(
                f"  {ckpt_name:<22s}  "
                f"{cm['f1']:>8.4f}  {cm['tpr']:>8.4f}  {cm['fpr']:>8.4f}"
            )
    LOGGER.info("=" * 70)


if __name__ == "__main__":
    main()
