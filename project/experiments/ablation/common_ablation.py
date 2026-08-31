# coding: UTF-8
"""
Shared BERT ablation training code for ChnSentiCorp.

All ablation variants use the same training environment:
    dataset: chnsenticorp
    epochs: 3
    batch_size: 32
    learning_rate: 2e-5
    warmup: 0.05

Each variant only changes the model structure described in its config.
"""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# 仅保留最小引导推导,其余路径统一来自 common.paths
MODEL_ROOT = Path(__file__).resolve().parents[2] / "model"
sys.path.append(str(MODEL_ROOT))

from common import paths  # noqa: E402

ABLATION_ROOT = paths.ABLATION_DIR
BERT_PROJECT = paths.BERT_PROJECT
BERT_PRETRAIN = paths.BERT_PRETRAIN
DATA_ROOT = paths.CHNSENTICORP_DIR
RESULTS_ROOT = ABLATION_ROOT / "results"

sys.path.append(str(BERT_PROJECT))

from pytorch_pretrained import BertModel, BertTokenizer  # noqa: E402
from pytorch_pretrained.optimization import BertAdam  # noqa: E402

from common.data_utils import read_tsv  # noqa: E402
from common.metrics_utils import full_report  # noqa: E402


BASE_TRAINING_CONFIG = {
    "dataset": "chnsenticorp",
    "epochs": 3,
    "batch_size": 32,
    "learning_rate": 2e-5,
    "warmup": 0.05,
    "weight_decay": 0.01,
    "hidden_size": 768,
    "classifier_hidden": 256,
    "dropout": 0.3,
    "seed": 1,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def require_device():
    if not torch.cuda.is_available():
        raise EnvironmentError("BERT消融实验要求使用GPU，但PyTorch未检测到CUDA设备。")
    return torch.device("cuda")


class BertAblationDataset(Dataset):
    def __init__(self, file_path, tokenizer, pad_size, device):
        self.texts, self.labels = read_tsv(file_path)
        self.tokenizer = tokenizer
        self.pad_size = pad_size
        self.device = device

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        tokens = ["[CLS]"] + self.tokenizer.tokenize(self.texts[index])
        token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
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


class BertAblationModel(nn.Module):
    def __init__(self, bert_path, config):
        super().__init__()
        self.config = config
        self.bert = BertModel.from_pretrained(str(bert_path))
        for param in self.bert.parameters():
            param.requires_grad = True
        self.classifier = self.build_classifier(config)

    @staticmethod
    def build_classifier(config):
        head_type = config["head_type"]
        hidden_size = config["hidden_size"]
        classifier_hidden = config["classifier_hidden"]
        dropout = config["dropout"]

        if head_type == "linear":
            return nn.Linear(hidden_size, 2)
        if head_type == "mlp":
            return nn.Sequential(
                nn.Linear(hidden_size, classifier_hidden),
                nn.GELU(),
                nn.Linear(classifier_hidden, 2),
            )
        if head_type == "mlp_single_dropout":
            return nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, classifier_hidden),
                nn.GELU(),
                nn.Linear(classifier_hidden, 2),
            )
        if head_type == "mlp_double_dropout":
            return nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, classifier_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(classifier_hidden, 2),
            )
        raise ValueError(f"Unsupported head_type: {head_type}")

    def forward(self, input_ids, mask):
        _, pooled = self.bert(input_ids, attention_mask=mask, output_all_encoded_layers=False)
        return self.classifier(pooled)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    y_true = []
    y_pred = []
    with torch.no_grad():
        for input_ids, mask, labels in loader:
            outputs = model(input_ids, mask)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            pred = torch.max(outputs, dim=1)[1]
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(pred.cpu().numpy().tolist())
    report = full_report(y_true, y_pred)
    report["loss"] = total_loss / max(len(loader), 1)
    return report


def make_optimizer(model, config, train_loader_len):
    param_optimizer = list(model.named_parameters())
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
            "weight_decay": config["weight_decay"],
        },
        {
            "params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    return BertAdam(
        optimizer_grouped_parameters,
        lr=config["learning_rate"],
        warmup=config["warmup"],
        t_total=train_loader_len * config["epochs"],
    )


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def train_variant(variant_config):
    config = dict(BASE_TRAINING_CONFIG)
    config.update(variant_config)
    set_seed(config["seed"])
    device = require_device()
    tokenizer = BertTokenizer.from_pretrained(str(BERT_PRETRAIN))

    train_dataset = BertAblationDataset(DATA_ROOT / "train.txt", tokenizer, config["pad_size"], device)
    dev_dataset = BertAblationDataset(DATA_ROOT / "dev.txt", tokenizer, config["pad_size"], device)
    test_dataset = BertAblationDataset(DATA_ROOT / "test.txt", tokenizer, config["pad_size"], device)

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=config["batch_size"], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    model = BertAblationModel(BERT_PRETRAIN, config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, config, len(train_loader))

    variant_dir = RESULTS_ROOT / config["variant_id"]
    checkpoint_path = variant_dir / f"{config['variant_id']}_chnsenticorp.pt"
    result_path = variant_dir / f"{config['variant_id']}_chnsenticorp_result.json"
    best_f1 = -1.0
    start_time = time.time()

    for epoch in range(config["epochs"]):
        model.train()
        for input_ids, mask, labels in train_loader:
            model.zero_grad()
            outputs = model(input_ids, mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        dev_report = evaluate(model, dev_loader, criterion)
        dev_f1 = dev_report["metrics"]["f1"]
        print(f"{config['variant_id']} Epoch {epoch + 1}/{config['epochs']} Dev F1: {dev_f1:.4f}")
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            variant_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "bert_path": str(BERT_PRETRAIN),
                    "best_dev_f1": best_f1,
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_report = evaluate(model, test_loader, criterion)
    payload = {
        "variant_id": config["variant_id"],
        "variant_name": config["variant_name"],
        "dataset": config["dataset"],
        "checkpoint": str(checkpoint_path),
        "train_time_seconds": time.time() - start_time,
        "best_dev_f1": best_f1,
        "config": config,
        **test_report,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_json(result_path, payload)
    print(f"Result saved to: {result_path}")
    print(test_report["metrics"])
    return payload
