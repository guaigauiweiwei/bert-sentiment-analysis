#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集健康度检查工具

检查内容:
1. train/dev/test 类别分布
2. 文本长度分布
3. 单个划分内部重复文本
4. train-dev、train-test、dev-test 之间重复文本
5. 相同文本对应不同标签的标注冲突
6. 可选生成去泄漏、去冲突后的 cleaned_dataset 副本
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "unified_dataset"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "health_reports"
DEFAULT_CLEAN_ROOT = PROJECT_ROOT / "data" / "cleaned_dataset"


def normalize_text(text):
    return " ".join(text.strip().split())


def read_split(path):
    rows = []
    bad_lines = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.rstrip("\n")
            if not raw.strip():
                continue
            if "\t" not in raw:
                bad_lines.append({"line": line_no, "content": raw[:120], "reason": "missing_tab"})
                continue
            text, label = raw.rsplit("\t", 1)
            label = label.strip()
            if label not in {"0", "1"}:
                bad_lines.append({"line": line_no, "content": raw[:120], "reason": "invalid_label"})
                continue
            rows.append({
                "line": line_no,
                "text": text,
                "norm_text": normalize_text(text),
                "label": int(label),
                "length": len(text),
            })
    return rows, bad_lines


def percentile(values, p):
    if not values:
        return 0
    values = sorted(values)
    index = int(round((len(values) - 1) * p))
    return values[index]


def split_summary(rows, bad_lines):
    labels = Counter(row["label"] for row in rows)
    lengths = [row["length"] for row in rows]
    text_counts = Counter(row["norm_text"] for row in rows)
    duplicate_texts = {text: count for text, count in text_counts.items() if count > 1}

    label_by_text = defaultdict(set)
    for row in rows:
        label_by_text[row["norm_text"]].add(row["label"])
    conflict_texts = {text: sorted(labels) for text, labels in label_by_text.items() if len(labels) > 1}

    return {
        "total": len(rows),
        "bad_line_count": len(bad_lines),
        "bad_line_examples": bad_lines[:20],
        "label_distribution": {
            "0_negative": labels.get(0, 0),
            "1_positive": labels.get(1, 0),
        },
        "label_ratio": {
            "0_negative": round(labels.get(0, 0) / len(rows), 6) if rows else 0,
            "1_positive": round(labels.get(1, 0) / len(rows), 6) if rows else 0,
        },
        "length_distribution": {
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "mean": round(mean(lengths), 4) if lengths else 0,
            "median": median(lengths) if lengths else 0,
            "p90": percentile(lengths, 0.90),
            "p95": percentile(lengths, 0.95),
            "p99": percentile(lengths, 0.99),
        },
        "duplicate_text_count": sum(count - 1 for count in duplicate_texts.values()),
        "duplicate_unique_text_count": len(duplicate_texts),
        "duplicate_examples": [
            {"text": text[:120], "count": count}
            for text, count in sorted(duplicate_texts.items(), key=lambda item: item[1], reverse=True)[:20]
        ],
        "conflict_text_count": len(conflict_texts),
        "conflict_examples": [
            {"text": text[:120], "labels": labels}
            for text, labels in list(conflict_texts.items())[:20]
        ],
    }


def overlap_summary(name_a, rows_a, name_b, rows_b):
    map_a = defaultdict(list)
    map_b = defaultdict(list)
    for row in rows_a:
        map_a[row["norm_text"]].append(row)
    for row in rows_b:
        map_b[row["norm_text"]].append(row)

    overlap_texts = sorted(set(map_a) & set(map_b))
    same_label = 0
    conflict_label = 0
    examples = []
    for text in overlap_texts:
        labels_a = {row["label"] for row in map_a[text]}
        labels_b = {row["label"] for row in map_b[text]}
        if labels_a == labels_b:
            same_label += 1
        else:
            conflict_label += 1
        if len(examples) < 20:
            examples.append({
                "text": text[:120],
                name_a + "_labels": sorted(labels_a),
                name_b + "_labels": sorted(labels_b),
                name_a + "_lines": [row["line"] for row in map_a[text]][:10],
                name_b + "_lines": [row["line"] for row in map_b[text]][:10],
            })

    return {
        "pair": f"{name_a}-{name_b}",
        "overlap_unique_text_count": len(overlap_texts),
        "same_label_overlap_count": same_label,
        "conflict_label_overlap_count": conflict_label,
        "examples": examples,
    }


def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(f"{row['text']}\t{row['label']}\n")


def make_cleaned_dataset(dataset_name, splits, output_root):
    """生成清洗副本: train优先，dev/test删除与train重复文本，同split内保留首次出现，冲突文本全部删除。"""
    label_sets = defaultdict(set)
    for rows in splits.values():
        for row in rows:
            label_sets[row["norm_text"]].add(row["label"])
    conflict_texts = {text for text, labels in label_sets.items() if len(labels) > 1}

    cleaned = {}
    used_texts = set()
    removed = {}
    for split_name in ["train", "dev", "test"]:
        rows = splits[split_name]
        kept = []
        seen_in_split = set()
        removed[split_name] = Counter()
        for row in rows:
            text = row["norm_text"]
            if text in conflict_texts:
                removed[split_name]["conflict_label"] += 1
                continue
            if text in seen_in_split:
                removed[split_name]["duplicate_inside_split"] += 1
                continue
            if split_name != "train" and text in used_texts:
                removed[split_name]["leakage_from_previous_split"] += 1
                continue
            kept.append(row)
            seen_in_split.add(text)
        used_texts.update(seen_in_split)
        cleaned[split_name] = kept
        write_tsv(output_root / dataset_name / f"{split_name}.txt", kept)

    return {
        "cleaned_path": str(output_root / dataset_name),
        "kept": {name: len(rows) for name, rows in cleaned.items()},
        "removed": {name: dict(counter) for name, counter in removed.items()},
    }


def inspect_dataset(dataset_dir, output_root, clean_root, write_cleaned):
    dataset_name = dataset_dir.name
    split_paths = {name: dataset_dir / f"{name}.txt" for name in ["train", "dev", "test"]}
    missing = [str(path) for path in split_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{dataset_name} 缺少文件: {missing}")

    splits = {}
    bad_lines = {}
    for name, path in split_paths.items():
        splits[name], bad_lines[name] = read_split(path)

    report = {
        "dataset": dataset_name,
        "source_path": str(dataset_dir),
        "splits": {
            name: split_summary(splits[name], bad_lines[name])
            for name in ["train", "dev", "test"]
        },
        "cross_split_overlap": [
            overlap_summary("train", splits["train"], "dev", splits["dev"]),
            overlap_summary("train", splits["train"], "test", splits["test"]),
            overlap_summary("dev", splits["dev"], "test", splits["test"]),
        ],
    }

    if write_cleaned:
        report["cleaned_dataset"] = make_cleaned_dataset(dataset_name, splits, clean_root)

    output_root.mkdir(parents=True, exist_ok=True)
    report_path = output_root / f"{dataset_name}_health_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print_brief_report(report, report_path)
    return report


def print_brief_report(report, report_path):
    print("=" * 80)
    print(f"Dataset: {report['dataset']}")
    print(f"Report: {report_path}")
    for split_name, summary in report["splits"].items():
        print(
            f"{split_name}: total={summary['total']}, "
            f"neg={summary['label_distribution']['0_negative']}, "
            f"pos={summary['label_distribution']['1_positive']}, "
            f"dup={summary['duplicate_text_count']}, "
            f"conflict={summary['conflict_text_count']}, "
            f"len_mean={summary['length_distribution']['mean']}, "
            f"len_p95={summary['length_distribution']['p95']}"
        )
    for overlap in report["cross_split_overlap"]:
        print(
            f"{overlap['pair']}: overlap_unique={overlap['overlap_unique_text_count']}, "
            f"same_label={overlap['same_label_overlap_count']}, "
            f"conflict_label={overlap['conflict_label_overlap_count']}"
        )
    if "cleaned_dataset" in report:
        print(f"Cleaned dataset: {report['cleaned_dataset']['cleaned_path']}")
        print(f"Kept: {report['cleaned_dataset']['kept']}")
        print(f"Removed: {report['cleaned_dataset']['removed']}")


def main():
    parser = argparse.ArgumentParser(description="检查中文情感分析数据集健康度。")
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT), help="包含weibo/chnsenticorp的数据根目录")
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT), help="健康报告输出目录")
    parser.add_argument("--clean_root", default=str(DEFAULT_CLEAN_ROOT), help="清洗后数据集输出目录")
    parser.add_argument("--datasets", nargs="+", default=["weibo", "chnsenticorp"], help="要检查的数据集名称")
    parser.add_argument("--write_cleaned", action="store_true", help="生成去重去泄漏后的数据集副本")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    clean_root = Path(args.clean_root)
    reports = []
    for dataset_name in args.datasets:
        reports.append(inspect_dataset(data_root / dataset_name, output_root, clean_root, args.write_cleaned))

    summary_path = output_root / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)
    print("=" * 80)
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
