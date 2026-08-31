# coding: UTF-8
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.torch_text_runner import train_text_model


MODEL_NAME = "BiLSTM"

CONFIG = {
    "vocab_size": 8000,
    "min_freq": 1,
    "max_len": 128,
    "batch_size": 128,
    "epochs": 8,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "max_grad_norm": 5.0,
    "embedding_dim": 128,
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.5,
}


class BiLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, CONFIG["embedding_dim"], padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=CONFIG["embedding_dim"],
            hidden_size=CONFIG["hidden_size"],
            num_layers=CONFIG["num_layers"],
            batch_first=True,
            bidirectional=True,
            dropout=CONFIG["dropout"],
        )
        self.dropout = nn.Dropout(CONFIG["dropout"])
        self.fc = nn.Linear(CONFIG["hidden_size"] * 2, 2)

    def forward(self, inputs):
        embedded = self.embedding(inputs)
        output, _ = self.lstm(embedded)
        pooled = torch.max(output, dim=1)[0]
        return self.fc(self.dropout(pooled))


def model_factory(vocab_size):
    return BiLSTM(vocab_size)


def train_and_evaluate(dataset_name="weibo"):
    return train_text_model(MODEL_NAME, model_factory, CONFIG, dataset_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate BiLSTM sentiment model.")
    parser.add_argument("--dataset", default="weibo", choices=["weibo", "chnsenticorp"])
    args = parser.parse_args()
    train_and_evaluate(args.dataset)
