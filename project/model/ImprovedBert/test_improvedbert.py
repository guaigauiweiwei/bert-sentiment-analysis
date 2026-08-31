# coding: UTF-8
import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(MODEL_ROOT))

from common import paths  # noqa: E402

BERT_PROJECT = paths.BERT_PROJECT
sys.path.append(str(BERT_PROJECT))
sys.path.append(str(Path(__file__).resolve().parent))

from pytorch_pretrained import BertTokenizer

from common.result_utils import save_result
from improvedbert import CONFIG, MODEL_NAME, BertTextDataset, ImprovedBert, evaluate, require_device


def main():
    parser = argparse.ArgumentParser(description="Test ImprovedBert sentiment model.")
    parser.add_argument("--checkpoint", default=str(paths.checkpoint_path(MODEL_NAME, "improvedbert.pt")))
    parser.add_argument("--test_path", default=str(paths.WEIBO_TEST))
    parser.add_argument("--dataset_name", default="weibo")
    args = parser.parse_args()

    device = require_device()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    bert_path = checkpoint.get("bert_path") or str(paths.BERT_PRETRAIN)
    tokenizer = BertTokenizer.from_pretrained(bert_path)
    dataset = BertTextDataset(args.test_path, tokenizer, CONFIG["pad_size"], device)
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=False)

    model = ImprovedBert(bert_path).to(device)
    model.load_state_dict(checkpoint["model_state"])
    criterion = torch.nn.CrossEntropyLoss()
    report = evaluate(model, loader, criterion)
    result_file = save_result(MODEL_NAME, args.dataset_name, {"checkpoint": args.checkpoint, **report})
    print(f"{MODEL_NAME} test result saved to: {result_file}")
    print(report["metrics"])
    print(report["classification_report"])
    print(report["confusion_matrix"])


if __name__ == "__main__":
    main()
