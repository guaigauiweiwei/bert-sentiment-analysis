# coding: UTF-8
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common_ablation import train_variant


VARIANT_CONFIG = {
    "variant_id": "01_baseline",
    "variant_name": "BERT baseline: max_len=32 + linear classifier",
    "pad_size": 32,
    "head_type": "linear",
}


if __name__ == "__main__":
    train_variant(VARIANT_CONFIG)
