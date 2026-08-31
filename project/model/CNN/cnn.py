# coding: UTF-8
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.torch_text_runner import train_text_model


MODEL_NAME = "CNN"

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
    "num_filters": 128,
    "filter_sizes": [3, 4, 5],
    "dropout": 0.5,
}


class CNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, CONFIG["embedding_dim"], padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(CONFIG["embedding_dim"], CONFIG["num_filters"], kernel_size=size)
            for size in CONFIG["filter_sizes"]
        ])
        self.dropout = nn.Dropout(CONFIG["dropout"])
        self.fc = nn.Linear(CONFIG["num_filters"] * len(CONFIG["filter_sizes"]), 2)

    def forward(self, inputs):
        embedded = self.embedding(inputs).permute(0, 2, 1)
        conv_outputs = [F.relu(conv(embedded)) for conv in self.convs]
        pooled = [F.max_pool1d(output, output.size(2)).squeeze(2) for output in conv_outputs]
        out = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(out)


def model_factory(vocab_size):
    return CNN(vocab_size)


def train_and_evaluate(dataset_name="weibo"):
    return train_text_model(MODEL_NAME, model_factory, CONFIG, dataset_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate CNN sentiment model.")
    parser.add_argument("--dataset", default="weibo", choices=["weibo", "chnsenticorp"])
    args = parser.parse_args()
    train_and_evaluate(args.dataset)
