# coding: UTF-8
"""
Run Weibo robustness evaluation with existing trained checkpoints.

This script does not retrain any model. It builds four robustness test sets,
evaluates SVM, CNN, BiLSTM, BERT and ImprovedBert on the original Weibo test set
and the robustness variants, then saves one JSON result file to:
    project/experiments/robustness/results/weibo_robustness_results.json
"""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import joblib

try:
    import torch
    from torch.utils.data import DataLoader
except ModuleNotFoundError as exc:
    raise SystemExit(
        "当前 Python 环境缺少 PyTorch。请使用项目训练环境(含 torch)的 Python 解释器运行。"
    ) from exc


# 仅保留最小引导推导,其余路径统一来自 common.paths
MODEL_ROOT = Path(__file__).resolve().parents[2] / "model"
sys.path.insert(0, str(MODEL_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "datapreprocess"))

from build_robustness_datasets import ROBUSTNESS_VARIANTS, build_datasets  # noqa: E402
from common import paths  # noqa: E402
from common.data_utils import TextDataset, read_tsv  # noqa: E402
from common.metrics_utils import full_report  # noqa: E402

MODEL_ROOT = paths.MODEL_ROOT
RESULTS_DIR = paths.RESULTS_DIR
ROBUSTNESS_ROOT = paths.ROBUSTNESS_DIR
ROBUSTNESS_DATA_DIR = ROBUSTNESS_ROOT / "data"
ROBUSTNESS_RESULTS_DIR = ROBUSTNESS_ROOT / "results"
ORIGINAL_WEIBO_TEST = paths.WEIBO_TEST


MODEL_NAMES = ["SVM", "CNN", "BiLSTM", "BERT", "ImprovedBert"]


def require_device():
    if not torch.cuda.is_available():
        raise EnvironmentError("鲁棒性测试中的 CNN、BiLSTM、BERT 和 ImprovedBert 需要 CUDA GPU。")
    return torch.device("cuda")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved result JSON: {path}")


def get_test_sets(include_original=True):
    test_sets = []
    if include_original:
        test_sets.append({
            "name": "weibo_original",
            "file": str(ORIGINAL_WEIBO_TEST),
            "description": "原始 Weibo 测试集，不做扰动，作为鲁棒性测试基准。",
        })
    for variant_name, spec in ROBUSTNESS_VARIANTS.items():
        test_sets.append({
            "name": variant_name,
            "file": str(ROBUSTNESS_DATA_DIR / spec["filename"]),
            "description": spec["description"],
        })
    return test_sets


def evaluate_svm(test_path):
    checkpoint = RESULTS_DIR / "checkpoints" / "SVM" / "svm.joblib"
    texts, labels = read_tsv(test_path)
    model = joblib.load(checkpoint)
    pred = model.predict(texts)
    report = full_report(labels, pred)
    report["checkpoint"] = str(checkpoint)
    return report


def import_module_from_dir(module_dir, module_name):
    module_dir = str(module_dir)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    return importlib.import_module(module_name)


def evaluate_torch_text_model(model_name, test_path, device):
    if model_name == "CNN":
        module = import_module_from_dir(MODEL_ROOT / "CNN", "cnn")
        checkpoint = RESULTS_DIR / "checkpoints" / "CNN" / "cnn.pt"
    elif model_name == "BiLSTM":
        module = import_module_from_dir(MODEL_ROOT / "BiLSTM", "bilstm")
        checkpoint = RESULTS_DIR / "checkpoints" / "BiLSTM" / "bilstm.pt"
    else:
        raise ValueError(f"Unsupported torch text model: {model_name}")

    ckpt = torch.load(checkpoint, map_location=device)
    config = ckpt["config"]
    vocab = ckpt["vocab"]
    texts, labels = read_tsv(test_path)
    dataset = TextDataset(texts, labels, vocab, config["max_len"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False)
    model = module.model_factory(len(vocab)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    criterion = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    y_true = []
    y_pred = []
    with torch.no_grad():
        for inputs, batch_labels in loader:
            inputs = inputs.to(device)
            batch_labels = batch_labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, batch_labels)
            total_loss += loss.item()
            pred = torch.max(outputs, dim=1)[1]
            y_true.extend(batch_labels.cpu().numpy().tolist())
            y_pred.extend(pred.cpu().numpy().tolist())

    report = full_report(y_true, y_pred)
    report["loss"] = total_loss / max(len(loader), 1)
    report["checkpoint"] = str(checkpoint)
    return report


def evaluate_improvedbert(test_path, device):
    improved_dir = MODEL_ROOT / "ImprovedBert"
    sys.path.insert(0, str(improved_dir))
    improvedbert = importlib.import_module("improvedbert")
    from pytorch_pretrained import BertTokenizer

    checkpoint = RESULTS_DIR / "checkpoints" / "ImprovedBert" / "improvedbert.pt"
    ckpt = torch.load(checkpoint, map_location=device)
    bert_path = ckpt.get("bert_path", str(paths.BERT_PRETRAIN))
    tokenizer = BertTokenizer.from_pretrained(bert_path)
    dataset = improvedbert.BertTextDataset(test_path, tokenizer, improvedbert.CONFIG["pad_size"], device)
    loader = DataLoader(dataset, batch_size=improvedbert.CONFIG["batch_size"], shuffle=False)
    model = improvedbert.ImprovedBert(bert_path).to(device)
    model.load_state_dict(ckpt["model_state"])
    criterion = torch.nn.CrossEntropyLoss()
    report = improvedbert.evaluate(model, loader, criterion)
    report["checkpoint"] = str(checkpoint)
    return report


def find_bert_checkpoint():
    result_file = RESULTS_DIR / "BERT_weibo_result.json"
    if result_file.exists():
        checkpoint = load_json(result_file).get("checkpoint")
        if checkpoint and Path(checkpoint).exists():
            return Path(checkpoint)
    save_dir = paths.BERT_SAVED
    ckpt_files = sorted(save_dir.glob("*.ckpt"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not ckpt_files:
        raise FileNotFoundError(f"未找到 BERT checkpoint: {save_dir}")
    return ckpt_files[0]


def expected_weibo_f1(model_name):
    result_file = RESULTS_DIR / f"{model_name}_weibo_result.json"
    if not result_file.exists():
        return None
    payload = load_json(result_file)
    return payload.get("metrics", {}).get("f1")


def evaluate_bert(test_path, device):
    bert_dir = paths.BERT_PROJECT
    sys.path.insert(0, str(bert_dir))
    bert_model = importlib.import_module("bert_model")
    bert_config = importlib.import_module("config")
    bert_dataloader = importlib.import_module("dataloader")
    bert_train = importlib.import_module("train")

    checkpoint = find_bert_checkpoint()
    config_inf = bert_config.Config("weibo")
    config_inf.current_checkpoint = str(checkpoint)
    dataset = bert_dataloader.Dataset(str(test_path), config_inf)
    loader = DataLoader(dataset, batch_size=config_inf.batch_size, shuffle=False)
    model = bert_model.Model(config_inf.bert_path, config_inf.hidden_size, config_inf.num_classes).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    loss, metrics, classification_report, confusion_matrix = bert_train.evaluate(model, loader, test=True)
    return {
        "checkpoint": str(checkpoint),
        "loss": float(loss),
        "metrics": metrics,
        "classification_report": classification_report,
        "confusion_matrix": confusion_matrix.tolist(),
    }


def evaluate_model(model_name, test_path, device):
    start_time = time.time()
    if model_name == "SVM":
        report = evaluate_svm(test_path)
    elif model_name in {"CNN", "BiLSTM"}:
        report = evaluate_torch_text_model(model_name, test_path, device)
    elif model_name == "BERT":
        report = evaluate_bert(test_path, device)
    elif model_name == "ImprovedBert":
        report = evaluate_improvedbert(test_path, device)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    report["time_usage_seconds"] = time.time() - start_time
    return report


def run_robustness(models=None, include_original=True, rebuild_data=True):
    models = models or MODEL_NAMES
    if rebuild_data:
        data_summary = build_datasets(ORIGINAL_WEIBO_TEST, ROBUSTNESS_DATA_DIR)
    else:
        data_summary = {"source_file": str(ORIGINAL_WEIBO_TEST), "output_dir": str(ROBUSTNESS_DATA_DIR)}

    device = require_device() if any(model != "SVM" for model in models) else torch.device("cpu")
    test_sets = get_test_sets(include_original=include_original)
    results = {
        "task": "weibo_robustness",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_test_file": str(ORIGINAL_WEIBO_TEST),
        "data_summary": data_summary,
        "test_sets": test_sets,
        "models": models,
        "results": {},
        "f1_summary": {},
        "warnings": [],
    }

    for test_set in test_sets:
        test_name = test_set["name"]
        test_path = test_set["file"]
        if not Path(test_path).exists():
            raise FileNotFoundError(f"鲁棒性测试集不存在: {test_path}")
        results["results"][test_name] = {}
        results["f1_summary"][test_name] = {}
        print("=" * 80)
        print(f"Test set: {test_name} -> {test_path}")
        for model_name in models:
            print(f"Evaluating {model_name} on {test_name}...")
            report = evaluate_model(model_name, test_path, device)
            results["results"][test_name][model_name] = report
            results["f1_summary"][test_name][model_name] = report["metrics"]["f1"]
            print(f"{model_name} F1 = {report['metrics']['f1']:.4f}")
            if test_name == "weibo_original":
                expected_f1 = expected_weibo_f1(model_name)
                actual_f1 = report["metrics"]["f1"]
                if expected_f1 is not None and abs(actual_f1 - expected_f1) > 0.02:
                    warning = (
                        f"{model_name} 原始 Weibo F1={actual_f1:.4f}, "
                        f"但已有 {model_name}_weibo_result.json 中 F1={expected_f1:.4f}; "
                        "当前 checkpoint 可能不是 Weibo 训练得到的权重，请确认 checkpoint 是否被后续训练覆盖。"
                    )
                    results["warnings"].append(warning)
                    print(f"WARNING: {warning}")

    save_json(paths.ROBUSTNESS_RESULTS_FILE, results)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Weibo robustness evaluation.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODEL_NAMES,
        choices=MODEL_NAMES,
        help="Models to evaluate.",
    )
    parser.add_argument("--no_original", action="store_true", help="Do not evaluate the original Weibo test set.")
    parser.add_argument("--no_rebuild_data", action="store_true", help="Use existing robustness test sets.")
    args = parser.parse_args()
    run_robustness(
        models=args.models,
        include_original=not args.no_original,
        rebuild_data=not args.no_rebuild_data,
    )


if __name__ == "__main__":
    main()
