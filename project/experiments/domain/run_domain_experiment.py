# coding: UTF-8
"""
ChnSentiCorp domain experiment for ImprovedBert.

What this script does:
1. Rebuild domain labels (hotel / notebook / book) for ChnSentiCorp splits.
2. Export per-domain train/dev/test files.
3. Evaluate the existing ImprovedBert checkpoint on each domain-specific test set.
4. Save JSON / CSV summaries for thesis writing.

Run:
    python project\\experiments\\domain\\run_domain_experiment.py

Optional:
    python project\\experiments\\domain\\run_domain_experiment.py --checkpoint <path_to_checkpoint>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset


# 仅保留最小引导推导,其余路径统一来自 common.paths
MODEL_ROOT = Path(__file__).resolve().parents[2] / "model"
sys.path.insert(0, str(MODEL_ROOT))

from common import paths  # noqa: E402
from common.data_utils import read_tsv  # noqa: E402
from common.metrics_utils import full_report  # noqa: E402

DATA_ROOT = paths.CHNSENTICORP_DIR
OUTPUT_ROOT = paths.DOMAIN_DIR / "output"
DOMAIN_DATA_ROOT = OUTPUT_ROOT / "domain_datasets"
SUMMARY_JSON = paths.DOMAIN_RESULT_FILE
SUMMARY_CSV = paths.DOMAIN_METRICS_FILE
ASSIGNMENT_CSV = OUTPUT_ROOT / "domain_assignments.csv"

DEFAULT_CHECKPOINT = paths.CHECKPOINT_DIR / "ImprovedBert" / "improvedbert_chnsenticorp.pt"

sys.path.insert(0, str(paths.BERT_PROJECT))
sys.path.insert(0, str(paths.IMPROVED_BERT_DIR))

from pytorch_pretrained import BertTokenizer  # noqa: E402
from improvedbert import ImprovedBert  # noqa: E402


DOMAIN_LABELS = {
    "hotel": "酒店住宿",
    "notebook": "笔记本电脑",
    "book": "书籍阅读",
}

DOMAIN_KEYWORDS = {
    "hotel": [
        "酒店", "宾馆", "入住", "前台", "房间", "客房", "早餐", "大堂", "海景", "双床",
        "卫生间", "浴室", "服务", "退房", "位置", "交通", "商务房", "单人房", "床", "被子",
        "枕头", "空调", "泳池", "电梯", "度假", "携程", "住的", "住宿", "房价", "标间",
    ],
    "notebook": [
        "笔记本", "键盘", "散热", "硬盘", "内存", "显卡", "电池", "续航", "摄像头", "屏幕",
        "适配器", "分区", "驱动", "预装", "重装", "系统", "接口", "风扇", "开机", "主板",
        "性能", "做工", "小键盘", "光驱", "cpu", "usb", "win7", "xp", "office", "机器",
        "外接电源", "兼容", "触摸板", "模具", "钢琴漆",
    ],
    "book": [
        "这本书", "本书", "书", "作者", "出版社", "版本", "内容", "阅读", "印刷", "装帧",
        "封面", "第6卷", "卷", "译", "翻译", "当当", "孩子", "推荐", "值得看", "读完", "买书",
        "盗版", "正版", "逻辑思维", "教材", "文字", "章节", "小说", "读者", "纸张", "物流",
        "到货", "书店", "订书",
    ],
}


@dataclass
class Sample:
    split: str
    text: str
    label: int
    domain: str
    source: str
    score_detail: Dict[str, int]


class BertEvalDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer: BertTokenizer, pad_size: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.pad_size = pad_size

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        text = self.texts[index]
        tokens = ["[CLS]"] + self.tokenizer.tokenize(text)
        token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        if len(token_ids) < self.pad_size:
            mask = [1] * len(token_ids) + [0] * (self.pad_size - len(token_ids))
            token_ids += [0] * (self.pad_size - len(token_ids))
        else:
            token_ids = token_ids[: self.pad_size]
            mask = [1] * self.pad_size
        return (
            torch.LongTensor(token_ids),
            torch.LongTensor(mask),
            torch.LongTensor([self.labels[index]]).squeeze(0),
        )


def normalize_text(text: str) -> str:
    return text.lower().replace(" ", "")


def keyword_scores(text: str) -> Dict[str, int]:
    normalized = normalize_text(text)
    scores: Dict[str, int] = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if keyword.lower().replace(" ", "") in normalized:
                score += 1
        scores[domain] = score
    return scores


def rule_assign_domain(text: str) -> Tuple[str | None, Dict[str, int]]:
    scores = keyword_scores(text)
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_domain, best_score = ranked[0]
    second_score = ranked[1][1]
    if best_score == 0:
        return None, scores
    if best_score == second_score:
        return None, scores
    return best_domain, scores


def build_weak_supervision_model(texts: List[str], labels: List[str]) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 2), max_features=50000)),
            ("svm", LinearSVC(C=1.0, class_weight="balanced", random_state=1)),
        ]
    ).fit(texts, labels)


def rebuild_domain_labels() -> List[Sample]:
    split_rows: Dict[str, List[Tuple[str, int]]] = {}
    for split in ("train", "dev", "test"):
        texts, labels = read_tsv(DATA_ROOT / f"{split}.txt")
        split_rows[split] = list(zip(texts, labels))

    weak_texts: List[str] = []
    weak_domains: List[str] = []
    pending_rows: List[Tuple[str, str, int, Dict[str, int]]] = []
    assigned: List[Sample] = []

    for split, rows in split_rows.items():
        for text, label in rows:
            domain, scores = rule_assign_domain(text)
            if domain is not None:
                weak_texts.append(text)
                weak_domains.append(domain)
                assigned.append(Sample(split, text, label, domain, "keyword_rule", scores))
            else:
                pending_rows.append((split, text, label, scores))

    if not weak_texts:
        raise RuntimeError("未能通过领域关键词找到任何高置信样本，无法继续构建分领域实验。")

    classifier = build_weak_supervision_model(weak_texts, weak_domains)

    for split, text, label, scores in pending_rows:
        predicted = str(classifier.predict([text])[0])
        assigned.append(Sample(split, text, label, predicted, "weak_supervision", scores))

    return assigned


def write_domain_datasets(samples: List[Sample]) -> Dict[str, Dict[str, int]]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    DOMAIN_DATA_ROOT.mkdir(parents=True, exist_ok=True)

    domain_stats: Dict[str, Dict[str, int]] = {}

    for domain in DOMAIN_LABELS:
        domain_dir = DOMAIN_DATA_ROOT / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev", "test"):
            split_samples = [item for item in samples if item.domain == domain and item.split == split]
            with (domain_dir / f"{split}.txt").open("w", encoding="utf-8") as f:
                for item in split_samples:
                    f.write(f"{item.text}\t{item.label}\n")

    with ASSIGNMENT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "domain", "domain_name", "label", "assignment_source", "text"])
        for item in samples:
            writer.writerow([item.split, item.domain, DOMAIN_LABELS[item.domain], item.label, item.source, item.text])

    for domain in DOMAIN_LABELS:
        domain_stats[domain] = {}
        for split in ("train", "dev", "test"):
            split_samples = [item for item in samples if item.domain == domain and item.split == split]
            domain_stats[domain][split] = len(split_samples)

    return domain_stats


def compute_domain_dataset_summary(samples: List[Sample]) -> Dict[str, Dict[str, object]]:
    summary: Dict[str, Dict[str, object]] = {}
    for domain, domain_name in DOMAIN_LABELS.items():
        domain_samples = [item for item in samples if item.domain == domain]
        test_samples = [item for item in domain_samples if item.split == "test"]
        positives = sum(item.label for item in domain_samples)
        rule_count = sum(1 for item in domain_samples if item.source == "keyword_rule")
        avg_len = sum(len(item.text) for item in domain_samples) / max(len(domain_samples), 1)
        summary[domain] = {
            "domain_name": domain_name,
            "total_samples": len(domain_samples),
            "train_samples": sum(1 for item in domain_samples if item.split == "train"),
            "dev_samples": sum(1 for item in domain_samples if item.split == "dev"),
            "test_samples": len(test_samples),
            "positive_samples": positives,
            "negative_samples": len(domain_samples) - positives,
            "positive_ratio": round(positives / max(len(domain_samples), 1), 4),
            "avg_text_length": round(avg_len, 2),
            "keyword_rule_ratio": round(rule_count / max(len(domain_samples), 1), 4),
        }
    return summary


def load_improvedbert(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    bert_path = checkpoint.get(
        "bert_path",
        str(paths.BERT_PRETRAIN),
    )
    tokenizer = BertTokenizer.from_pretrained(bert_path)
    model = ImprovedBert(bert_path).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    config = checkpoint.get("config", {})
    pad_size = int(config.get("pad_size", 64))
    batch_size = int(config.get("batch_size", 64))
    return model, tokenizer, pad_size, batch_size


def evaluate_domain(model, tokenizer, pad_size: int, batch_size: int, test_path: Path, device: torch.device):
    rows = read_tsv(test_path)
    texts = [text for text, _ in rows]
    labels = [label for _, label in rows]
    dataset = BertEvalDataset(texts, labels, tokenizer, pad_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for input_ids, mask, batch_labels in loader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            outputs = model(input_ids, mask)
            pred = torch.max(outputs, dim=1)[1]
            y_true.extend(batch_labels.tolist())
            y_pred.extend(pred.cpu().tolist())

    return full_report(y_true, y_pred)


def run_improvedbert_domain_eval(checkpoint_path: Path) -> Dict[str, Dict[str, object]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, pad_size, batch_size = load_improvedbert(checkpoint_path, device)

    results: Dict[str, Dict[str, object]] = {}
    for domain in DOMAIN_LABELS:
        report = evaluate_domain(
            model,
            tokenizer,
            pad_size,
            batch_size,
            DOMAIN_DATA_ROOT / domain / "test.txt",
            device,
        )
        results[domain] = {
            "domain_name": DOMAIN_LABELS[domain],
            **report,
        }
    return results


def write_summary(
    checkpoint_path: Path,
    dataset_summary: Dict[str, Dict[str, object]],
    eval_results: Dict[str, Dict[str, object]],
    elapsed_seconds: float,
) -> None:
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(checkpoint_path),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "dataset_summary": dataset_summary,
        "domain_results": eval_results,
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with SUMMARY_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "领域",
                "测试集样本数",
                "准确率",
                "精确率",
                "召回率",
                "F1",
                "宏平均F1",
                "平均文本长度",
                "正样本占比",
            ]
        )
        for domain in DOMAIN_LABELS:
            metrics = eval_results[domain]["metrics"]
            dataset_info = dataset_summary[domain]
            writer.writerow(
                [
                    eval_results[domain]["domain_name"],
                    dataset_info["test_samples"],
                    round(metrics["accuracy"], 4),
                    round(metrics["precision"], 4),
                    round(metrics["recall"], 4),
                    round(metrics["f1"], 4),
                    round(metrics["macro_f1"], 4),
                    dataset_info["avg_text_length"],
                    dataset_info["positive_ratio"],
                ]
            )


def print_console_summary(dataset_summary: Dict[str, Dict[str, object]], eval_results: Dict[str, Dict[str, object]]) -> None:
    print("=" * 80)
    print("ChnSentiCorp 分领域实验结果")
    print("=" * 80)
    for domain in DOMAIN_LABELS:
        dataset_info = dataset_summary[domain]
        metrics = eval_results[domain]["metrics"]
        print(f"[{eval_results[domain]['domain_name']}]")
        print(
            f"样本数(train/dev/test): "
            f"{dataset_info['train_samples']}/{dataset_info['dev_samples']}/{dataset_info['test_samples']}"
        )
        print(
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"Precision={metrics['precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}"
        )
        print(
            f"平均文本长度={dataset_info['avg_text_length']}, "
            f"正样本占比={dataset_info['positive_ratio']:.4f}, "
            f"规则标注占比={dataset_info['keyword_rule_ratio']:.4f}"
        )
        print("-" * 80)


def main():
    parser = argparse.ArgumentParser(description="Run ChnSentiCorp domain experiment for ImprovedBert.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"ImprovedBert checkpoint not found: {checkpoint_path}")

    start = time.time()
    samples = rebuild_domain_labels()
    write_domain_datasets(samples)
    dataset_summary = compute_domain_dataset_summary(samples)
    eval_results = run_improvedbert_domain_eval(checkpoint_path)
    elapsed = time.time() - start
    write_summary(checkpoint_path, dataset_summary, eval_results, elapsed)
    print_console_summary(dataset_summary, eval_results)
    print(f"结果已保存到: {SUMMARY_JSON}")
    print(f"指标汇总表已保存到: {SUMMARY_CSV}")
    print(f"领域样本明细已保存到: {ASSIGNMENT_CSV}")


if __name__ == "__main__":
    main()
