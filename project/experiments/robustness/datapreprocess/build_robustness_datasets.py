# coding: UTF-8
"""
Build Weibo robustness test sets without changing the original test file.

Input:
    project/data/cleaned_dataset/weibo/test.txt

Outputs:
    project/experiments/robustness/data/weibo_no_emoji.txt
    project/experiments/robustness/data/weibo_normalized_punctuation.txt
    project/experiments/robustness/data/weibo_no_emotion_symbols.txt
    project/experiments/robustness/data/weibo_weak_perturbation.txt
"""

import argparse
import hashlib
import re
import sys
from pathlib import Path


# 仅保留最小引导推导,其余路径统一来自 common.paths
MODEL_ROOT = Path(__file__).resolve().parents[3] / "model"
sys.path.insert(0, str(MODEL_ROOT))

from common import paths  # noqa: E402

DEFAULT_INPUT = paths.WEIBO_TEST
DEFAULT_OUTPUT_DIR = paths.ROBUSTNESS_DIR / "data"


EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "]+",
    flags=re.UNICODE,
)

TEXT_EMOTICON_PATTERN = re.compile(
    r"(\[[^\[\]\t]{1,8}\]|"
    r"(:-\)|:\)|:-D|:D|:-\(|:\(|;\)|;-D|T_T|QAQ|QwQ|orz|"
    r"哈哈+|呵呵+|嘻嘻+|呜呜+))",
    flags=re.IGNORECASE,
)

REPEATED_PUNCT_PATTERN = re.compile(r"([!！?？。~～…])\1+")
MULTISPACE_PATTERN = re.compile(r"\s+")


def read_tsv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if "\t" not in line:
                raise ValueError(f"Line {line_no} is not TSV: {line[:80]}")
            text, label = line.rsplit("\t", 1)
            rows.append((text, label))
    return rows


def normalize_spaces(text):
    return MULTISPACE_PATTERN.sub(" ", text).strip()


def remove_emoji(text):
    text = EMOJI_PATTERN.sub("", text)
    text = TEXT_EMOTICON_PATTERN.sub("", text)
    return normalize_spaces(text)


def normalize_repeated_punctuation(text):
    text = REPEATED_PUNCT_PATTERN.sub(r"\1", text)
    text = re.sub(r"(…)+", "…", text)
    return normalize_spaces(text)


def remove_emotion_symbols(text):
    text = remove_emoji(text)
    text = normalize_repeated_punctuation(text)
    text = re.sub(r"[!！?？~～…]+", "", text)
    return normalize_spaces(text)


def weak_perturbation(text, delete_ratio=0.05):
    """Deterministically remove a small number of non-space chars per sample."""
    chars = list(text)
    candidate_indexes = [idx for idx, char in enumerate(chars) if not char.isspace()]
    if len(candidate_indexes) < 10:
        return text
    delete_count = max(1, int(len(candidate_indexes) * delete_ratio))
    ranked = sorted(
        candidate_indexes,
        key=lambda idx: hashlib.md5(f"{text}|{idx}".encode("utf-8")).hexdigest(),
    )
    delete_indexes = set(ranked[:delete_count])
    perturbed = "".join(char for idx, char in enumerate(chars) if idx not in delete_indexes)
    return normalize_spaces(perturbed) or text


ROBUSTNESS_VARIANTS = {
    "weibo_no_emoji": {
        "filename": "weibo_no_emoji.txt",
        "description": "删除 emoji、颜文字和常见文本表情，检验模型对表情符号的依赖程度。",
        "processor": remove_emoji,
    },
    "weibo_normalized_punctuation": {
        "filename": "weibo_normalized_punctuation.txt",
        "description": "将连续重复情绪标点归一化，检验模型对重复标点强度特征的依赖程度。",
        "processor": normalize_repeated_punctuation,
    },
    "weibo_no_emotion_symbols": {
        "filename": "weibo_no_emotion_symbols.txt",
        "description": "删除表情符号并弱化显性情绪标点，检验表层情绪符号被削弱后的模型稳定性。",
        "processor": remove_emotion_symbols,
    },
    "weibo_weak_perturbation": {
        "filename": "weibo_weak_perturbation.txt",
        "description": "按固定随机规则删除少量非空白字符，检验轻微输入扰动下的模型稳定性。",
        "processor": weak_perturbation,
    },
}


def write_variant(rows, output_path, processor):
    changed = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for text, label in rows:
            processed = processor(text)
            if processed != text:
                changed += 1
            if not processed:
                processed = text
            f.write(f"{processed}\t{label}\n")
    return changed


def build_datasets(input_path=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT_DIR):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_tsv(input_path)
    summary = {
        "source_file": str(input_path),
        "output_dir": str(output_dir),
        "total_samples": len(rows),
        "variants": {},
    }

    for variant_name, spec in ROBUSTNESS_VARIANTS.items():
        output_path = output_dir / spec["filename"]
        changed = write_variant(rows, output_path, spec["processor"])
        summary["variants"][variant_name] = {
            "file": str(output_path),
            "description": spec["description"],
            "total_samples": len(rows),
            "changed_samples": changed,
        }
        print(f"Saved {variant_name}: {output_path} changed={changed}/{len(rows)}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Build Weibo robustness test sets.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Original cleaned Weibo test file.")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    args = parser.parse_args()
    build_datasets(args.input, args.output_dir)


if __name__ == "__main__":
    main()
