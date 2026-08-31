import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import paths
from common.data_utils import TextDataset, build_char_vocab, read_tsv
from common.metrics_utils import full_report
from common.result_utils import save_result


def require_device():
    if not torch.cuda.is_available():
        raise EnvironmentError("当前实验要求使用GPU，但PyTorch未检测到可用CUDA设备。")
    return torch.device("cuda")


def evaluate_model(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    y_true = []
    y_pred = []
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            pred = torch.max(outputs, dim=1)[1]
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(pred.cpu().numpy().tolist())
    report = full_report(y_true, y_pred)
    report["loss"] = total_loss / max(len(data_loader), 1)
    return report


def train_text_model(model_name, model_factory, config, dataset_name="weibo"):
    paths.ensure_dirs()
    device = require_device()
    dataset_files = paths.dataset_paths(dataset_name)
    train_texts, train_labels = read_tsv(dataset_files["train"])
    dev_texts, dev_labels = read_tsv(dataset_files["dev"])
    test_texts, test_labels = read_tsv(dataset_files["test"])

    vocab = build_char_vocab(train_texts, max_size=config["vocab_size"], min_freq=config["min_freq"])
    train_dataset = TextDataset(train_texts, train_labels, vocab, config["max_len"])
    dev_dataset = TextDataset(dev_texts, dev_labels, vocab, config["max_len"])
    test_dataset = TextDataset(test_texts, test_labels, vocab, config["max_len"])

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=config["batch_size"], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    model = model_factory(len(vocab)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])

    best_f1 = -1.0
    best_path = paths.checkpoint_path(model_name, f"{model_name.lower()}.pt")
    start_time = time.time()

    for epoch in range(config["epochs"]):
        model.train()
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
            optimizer.step()

        dev_report = evaluate_model(model, dev_loader, criterion, device)
        dev_f1 = dev_report["metrics"]["f1"]
        print(f"{model_name} Epoch {epoch + 1}/{config['epochs']} Dev F1: {dev_f1:.4f}")
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            torch.save({"model_state": model.state_dict(), "vocab": vocab, "config": config}, best_path)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_report = evaluate_model(model, test_loader, criterion, device)
    payload = {
        "checkpoint": str(best_path),
        "train_time_seconds": time.time() - start_time,
        "config": config,
        **test_report,
    }
    result_file = save_result(model_name, dataset_name, payload)
    print(f"{model_name} result saved to: {result_file}")
    print(test_report["metrics"])
    return payload


def test_text_model(model_name, model_factory, checkpoint_path, test_path, dataset_name):
    device = require_device()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    vocab = checkpoint["vocab"]
    texts, labels = read_tsv(test_path)
    dataset = TextDataset(texts, labels, vocab, config["max_len"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False)
    model = model_factory(len(vocab)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    criterion = nn.CrossEntropyLoss()
    report = evaluate_model(model, loader, criterion, device)
    result_file = save_result(model_name, dataset_name, {"checkpoint": str(checkpoint_path), **report})
    print(f"{model_name} test result saved to: {result_file}")
    print(report["metrics"])
    print(report["classification_report"])
    print(report["confusion_matrix"])
    return report
