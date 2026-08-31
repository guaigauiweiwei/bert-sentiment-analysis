# coding: UTF-8
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common_ablation import train_variant


VARIANT_CONFIG = {
    "variant_id": "05_improved_full",
    "variant_name": "ImprovedBert full: max_len=64 + double-dropout MLP classifier",
    "pad_size": 64,
    "head_type": "mlp_double_dropout",
}


if __name__ == "__main__":
    train_variant(VARIANT_CONFIG)
