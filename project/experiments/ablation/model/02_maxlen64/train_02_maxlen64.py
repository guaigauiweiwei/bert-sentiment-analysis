# coding: UTF-8
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from common_ablation import train_variant


VARIANT_CONFIG = {
    "variant_id": "02_maxlen64",
    "variant_name": "BERT + max_len=64",
    "pad_size": 64,
    "head_type": "linear",
}


if __name__ == "__main__":
    train_variant(VARIANT_CONFIG)
