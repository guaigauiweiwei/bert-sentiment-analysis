# coding: UTF-8
import csv
import json
import sys
from pathlib import Path


# 仅保留最小引导推导,其余路径统一来自 common.paths
MODEL_ROOT = Path(__file__).resolve().parents[2] / "model"
sys.path.insert(0, str(MODEL_ROOT))

from common import paths  # noqa: E402

ABLATION_ROOT = paths.ABLATION_DIR
RESULTS_ROOT = ABLATION_ROOT / "results"
SUMMARY_CSV = paths.ABLATION_SUMMARY_CSV
SUMMARY_JSON = paths.ABLATION_SUMMARY_JSON

VARIANT_ORDER = [
    "01_baseline",
    "02_maxlen64",
    "03_mlp_head",
    "04_mlp_dropout",
    "05_improved_full",
]

METRICS = ["accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1"]


def load_variant_result(variant_id):
    path = RESULTS_ROOT / variant_id / f"{variant_id}_chnsenticorp_result.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    row = {
        "variant_id": payload["variant_id"],
        "variant_name": payload["variant_name"],
        "checkpoint": payload["checkpoint"],
        "best_dev_f1": payload.get("best_dev_f1"),
        "loss": payload.get("loss"),
        "train_time_seconds": payload.get("train_time_seconds"),
        "pad_size": payload["config"].get("pad_size"),
        "head_type": payload["config"].get("head_type"),
    }
    for metric in METRICS:
        row[metric] = payload.get("metrics", {}).get(metric)
    return row


def main():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    rows = [load_variant_result(variant_id) for variant_id in VARIANT_ORDER]
    rows = [row for row in rows if row is not None]
    if not rows:
        raise FileNotFoundError(f"No ablation result JSON files found in {RESULTS_ROOT}")

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    fieldnames = [
        "variant_id",
        "variant_name",
        "pad_size",
        "head_type",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "macro_f1",
        "weighted_f1",
        "best_dev_f1",
        "loss",
        "train_time_seconds",
        "checkpoint",
    ]
    with open(SUMMARY_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved summary JSON: {SUMMARY_JSON}")
    print(f"Saved summary CSV: {SUMMARY_CSV}")
    for row in rows:
        print(f"{row['variant_id']}: F1={row['f1']:.4f}, Acc={row['accuracy']:.4f}")


if __name__ == "__main__":
    main()
