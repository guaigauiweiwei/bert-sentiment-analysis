# coding: UTF-8
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(MODEL_ROOT))

from common import paths  # noqa: E402

BERT_PROJECT = paths.BERT_PROJECT
sys.path.append(str(BERT_PROJECT))

from pytorch_pretrained import BertModel, BertTokenizer
from pytorch_pretrained.optimization import BertAdam

from common.data_utils import read_tsv
from common.metrics_utils import full_report
from common.result_utils import save_result


MODEL_NAME = "ImprovedBert"
PAD, CLS = "[PAD]", "[CLS]"

CONFIG = {
    "epochs": 4,
    "batch_size": 64,
    "pad_size": 64,
    "learning_rate": 2e-5,
    "hidden_size": 768,
    "dropout": 0.3,
    "classifier_hidden": 256,
    "warmup": 0.05,
}


def require_device():
    if not torch.cuda.is_available():
        raise EnvironmentError("当前实验要求使用GPU，但PyTorch未检测到可用CUDA设备。")
    return torch.device("cuda")


class BertTextDataset(Dataset):
    def __init__(self, file_path, tokenizer, pad_size, device):
        self.texts, self.labels = read_tsv(file_path)
        self.tokenizer = tokenizer
        self.pad_size = pad_size
        self.device = device

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        token = [CLS] + self.tokenizer.tokenize(self.texts[index])
        token_ids = self.tokenizer.convert_tokens_to_ids(token)
        if len(token_ids) < self.pad_size:
            mask = [1] * len(token_ids) + [0] * (self.pad_size - len(token_ids))
            token_ids += [0] * (self.pad_size - len(token_ids))
        else:
            token_ids = token_ids[:self.pad_size]
            mask = [1] * self.pad_size
        return (
            torch.LongTensor(token_ids).to(self.device),
            torch.LongTensor(mask).to(self.device),
            torch.LongTensor([self.labels[index]]).squeeze(0).to(self.device),
        )


class ImprovedBert(nn.Module):
    def __init__(self, bert_path):
        super().__init__()
        self.bert = BertModel.from_pretrained(str(bert_path))
        for param in self.bert.parameters():
            param.requires_grad = True
        self.classifier = nn.Sequential(
            nn.Dropout(CONFIG["dropout"]),
            nn.Linear(CONFIG["hidden_size"], CONFIG["classifier_hidden"]),
            nn.GELU(),
            nn.Dropout(CONFIG["dropout"]),
            nn.Linear(CONFIG["classifier_hidden"], 2),
        )

    def forward(self, input_ids, mask):
        _, pooled = self.bert(input_ids, attention_mask=mask, output_all_encoded_layers=False)
        return self.classifier(pooled)


def evaluate(model, data_loader, criterion):
    model.eval()
    total_loss = 0.0
    y_true = []
    y_pred = []
    with torch.no_grad():
        for input_ids, mask, labels in data_loader:
            outputs = model(input_ids, mask)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            pred = torch.max(outputs, dim=1)[1]
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(pred.cpu().numpy().tolist())
    report = full_report(y_true, y_pred)
    report["loss"] = total_loss / max(len(data_loader), 1)
    return report


def train_and_evaluate(dataset_name="weibo"):
    device = require_device()
    bert_path = paths.BERT_PRETRAIN
    tokenizer = BertTokenizer.from_pretrained(str(bert_path))
    dataset_files = paths.dataset_paths(dataset_name)

    train_dataset = BertTextDataset(dataset_files["train"], tokenizer, CONFIG["pad_size"], device)
    dev_dataset = BertTextDataset(dataset_files["dev"], tokenizer, CONFIG["pad_size"], device)
    test_dataset = BertTextDataset(dataset_files["test"], tokenizer, CONFIG["pad_size"], device)
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False)

    model = ImprovedBert(bert_path).to(device)
    criterion = nn.CrossEntropyLoss()
    param_optimizer = list(model.named_parameters())
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {"params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = BertAdam(
        optimizer_grouped_parameters,
        lr=CONFIG["learning_rate"],
        warmup=CONFIG["warmup"],
        t_total=len(train_loader) * CONFIG["epochs"],
    )

    best_f1 = -1.0
    best_path = paths.checkpoint_path(MODEL_NAME, "improvedbert.pt")
    start_time = time.time()

    for epoch in range(CONFIG["epochs"]):
        model.train()
        for input_ids, mask, labels in train_loader:
            model.zero_grad()
            outputs = model(input_ids, mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        dev_report = evaluate(model, dev_loader, criterion)
        dev_f1 = dev_report["metrics"]["f1"]
        print(f"{MODEL_NAME} Epoch {epoch + 1}/{CONFIG['epochs']} Dev F1: {dev_f1:.4f}")
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            torch.save({"model_state": model.state_dict(), "config": CONFIG, "bert_path": str(bert_path)}, best_path)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_report = evaluate(model, test_loader, criterion)
    payload = {
        "checkpoint": str(best_path),
        "train_time_seconds": time.time() - start_time,
        "config": CONFIG,
        **test_report,
    }
    result_file = save_result(MODEL_NAME, dataset_name, payload)
    print(f"{MODEL_NAME} result saved to: {result_file}")
    print(test_report["metrics"])
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate ImprovedBert sentiment model.")
    parser.add_argument("--dataset", default="weibo", choices=["weibo", "chnsenticorp"])
    args = parser.parse_args()
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.backends.cudnn.deterministic = True
    train_and_evaluate(args.dataset)
