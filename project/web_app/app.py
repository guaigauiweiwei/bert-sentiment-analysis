# coding: UTF-8
"""
Interactive web system for Chinese sentiment analysis based on ImprovedBert.

Run:
    D:\envs\dir\bert\python.exe project\web_app\app.py --port 5000

The web server uses only Python standard-library HTTP utilities. The model is
loaded lazily on the first analysis request, so the page opens quickly.
"""

import argparse
import json
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch


# 仅保留最小引导推导,其余路径统一来自 common.paths
MODEL_ROOT = Path(__file__).resolve().parents[1] / "model"
sys.path.insert(0, str(MODEL_ROOT))

from common import paths  # noqa: E402

WEB_ROOT = paths.WEB_ROOT
BERT_PROJECT = paths.BERT_PROJECT
IMPROVED_BERT_DIR = paths.IMPROVED_BERT_DIR
DEFAULT_CHECKPOINT = paths.DEFAULT_IMPROVEDBERT_CHECKPOINT
RESULTS_DIR = paths.RESULTS_DIR
ROBUSTNESS_RESULT_FILE = paths.ROBUSTNESS_RESULTS_FILE
DOMAIN_RESULT_FILE = paths.DOMAIN_RESULT_FILE

sys.path.insert(0, str(BERT_PROJECT))
sys.path.insert(0, str(IMPROVED_BERT_DIR))

from pytorch_pretrained import BertTokenizer  # noqa: E402
from improvedbert import CONFIG, ImprovedBert  # noqa: E402


LABELS = {
    0: {"name": "负面", "en": "Negative"},
    1: {"name": "正面", "en": "Positive"},
}


class SentimentService:
    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self.bert_path = None
        self.history = []
        self.stats = {"total": 0, "positive": 0, "negative": 0, "confidence_sum": 0.0}

    def load(self):
        if self.model is not None:
            return
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"模型权重不存在: {self.checkpoint_path}")

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.bert_path = checkpoint.get("bert_path", str(paths.BERT_PRETRAIN))
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.model = ImprovedBert(self.bert_path).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def encode(self, text):
        tokens = ["[CLS]"] + self.tokenizer.tokenize(text)
        token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        pad_size = CONFIG["pad_size"]
        if len(token_ids) < pad_size:
            mask = [1] * len(token_ids) + [0] * (pad_size - len(token_ids))
            token_ids += [0] * (pad_size - len(token_ids))
        else:
            token_ids = token_ids[:pad_size]
            mask = [1] * pad_size
        input_ids = torch.LongTensor([token_ids]).to(self.device)
        attention_mask = torch.LongTensor([mask]).to(self.device)
        return input_ids, attention_mask

    def analyze(self, text):
        text = " ".join(text.strip().split())
        if not text:
            raise ValueError("请输入需要分析的中文文本。")
        if len(text) > 500:
            raise ValueError("单次输入请控制在 500 个字符以内。")

        self.load()
        start = time.time()
        input_ids, mask = self.encode(text)
        with torch.no_grad():
            logits = self.model(input_ids, mask)
            probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().tolist()

        pred = int(max(range(len(probs)), key=lambda idx: probs[idx]))
        confidence = float(probs[pred])
        result = {
            "text": text,
            "label": pred,
            "sentiment": LABELS[pred]["name"],
            "sentiment_en": LABELS[pred]["en"],
            "confidence": confidence,
            "probabilities": {
                "negative": float(probs[0]),
                "positive": float(probs[1]),
            },
            "elapsed_ms": round((time.time() - start) * 1000, 2),
            "created_at": time.strftime("%H:%M:%S"),
        }
        self.record(result)
        return result

    def record(self, result):
        self.history.insert(0, result)
        self.history = self.history[:8]
        self.stats["total"] += 1
        if result["label"] == 1:
            self.stats["positive"] += 1
        else:
            self.stats["negative"] += 1
        self.stats["confidence_sum"] += result["confidence"]

    def snapshot(self):
        total = self.stats["total"]
        avg_confidence = self.stats["confidence_sum"] / total if total else 0.0
        return {
            "ok": True,
            "model": "ImprovedBert",
            "checkpoint": str(self.checkpoint_path),
            "device": str(self.device),
            "pad_size": CONFIG["pad_size"],
            "stats": {
                **self.stats,
                "avg_confidence": avg_confidence,
            },
            "history": self.history,
        }

    def experiment_summary(self):
        comparison = []
        for dataset in ["weibo", "chnsenticorp"]:
            dataset_label = "Weibo" if dataset == "weibo" else "ChnSentiCorp"
            for model in ["SVM", "CNN", "BiLSTM", "BERT", "ImprovedBert"]:
                result_file = RESULTS_DIR / f"{model}_{dataset}_result.json"
                if not result_file.exists():
                    continue
                with result_file.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
                metrics = payload.get("metrics", {})
                comparison.append({
                    "model": model,
                    "dataset": dataset,
                    "dataset_label": dataset_label,
                    "accuracy": float(metrics.get("accuracy", 0.0)),
                    "precision": float(metrics.get("precision", 0.0)),
                    "recall": float(metrics.get("recall", 0.0)),
                    "f1": float(metrics.get("f1", 0.0)),
                })

        robustness = []
        if ROBUSTNESS_RESULT_FILE.exists():
            with ROBUSTNESS_RESULT_FILE.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            labels = {
                "weibo_original": "原始测试集",
                "weibo_no_emoji": "去表情符号",
                "weibo_normalized_punctuation": "重复标点归一化",
                "weibo_no_emotion_symbols": "去显性情绪符号",
                "weibo_weak_perturbation": "弱扰动",
            }
            for test_set in [
                "weibo_original",
                "weibo_no_emoji",
                "weibo_normalized_punctuation",
                "weibo_no_emotion_symbols",
                "weibo_weak_perturbation",
            ]:
                row = payload.get("f1_summary", {}).get(test_set, {})
                robustness.append({
                    "name": test_set,
                    "label": labels.get(test_set, test_set),
                    "SVM": float(row.get("SVM", 0.0)),
                    "CNN": float(row.get("CNN", 0.0)),
                    "BiLSTM": float(row.get("BiLSTM", 0.0)),
                    "BERT": float(row.get("BERT", 0.0)),
                    "ImprovedBert": float(row.get("ImprovedBert", 0.0)),
                })
        return {"ok": True, "comparison": comparison, "robustness": robustness}

    def domain_summary(self):
        if not DOMAIN_RESULT_FILE.exists():
            return {"ok": False, "error": f"分领域结果文件不存在: {DOMAIN_RESULT_FILE}"}

        with DOMAIN_RESULT_FILE.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        rows = []
        for key in ["hotel", "notebook", "book"]:
            dataset_info = payload.get("dataset_summary", {}).get(key, {})
            result_info = payload.get("domain_results", {}).get(key, {})
            metrics = result_info.get("metrics", {})
            rows.append({
                "domain": key,
                "domain_name": dataset_info.get("domain_name", key),
                "test_samples": int(dataset_info.get("test_samples", 0)),
                "avg_text_length": float(dataset_info.get("avg_text_length", 0.0)),
                "positive_ratio": float(dataset_info.get("positive_ratio", 0.0)),
                "accuracy": float(metrics.get("accuracy", 0.0)),
                "precision": float(metrics.get("precision", 0.0)),
                "recall": float(metrics.get("recall", 0.0)),
                "f1": float(metrics.get("f1", 0.0)),
            })
        return {"ok": True, "rows": rows}


SERVICE = SentimentService()


class AppHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT / "static"), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            self.write_json(SERVICE.snapshot())
            return
        if path == "/api/experiments":
            self.write_json(SERVICE.experiment_summary())
            return
        if path == "/api/domain-results":
            self.write_json(SERVICE.domain_summary())
            return
        if path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/analyze":
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw or "{}")
            result = SERVICE.analyze(payload.get("text", ""))
            self.write_json({"ok": True, "result": result, **SERVICE.snapshot()})
        except Exception as exc:
            self.write_json({"ok": False, "error": str(exc)}, status=400)

    def write_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description="ImprovedBert sentiment analysis web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = parser.parse_args()

    SERVICE.checkpoint_path = Path(args.checkpoint)
    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    print(f"基于Bert的情感分析系统已启动: http://{args.host}:{args.port}")
    print(f"模型权重: {SERVICE.checkpoint_path}")
    print("首次分析时会加载 ImprovedBert 模型，请稍等数秒。")
    server.serve_forever()


if __name__ == "__main__":
    main()
