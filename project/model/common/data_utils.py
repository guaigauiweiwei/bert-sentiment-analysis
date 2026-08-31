from collections import Counter

import torch
from torch.utils.data import Dataset


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def read_tsv(path):
    texts = []
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            text, label = line.rsplit("\t", 1)
            texts.append(text)
            labels.append(int(label))
    return texts, labels


def build_char_vocab(texts, max_size=8000, min_freq=1):
    counter = Counter()
    for text in texts:
        counter.update(text)

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for char, freq in counter.most_common(max_size - len(vocab)):
        if freq < min_freq:
            break
        vocab[char] = len(vocab)
    return vocab


def encode_text(text, vocab, max_len):
    ids = [vocab.get(char, vocab[UNK_TOKEN]) for char in text[:max_len]]
    if len(ids) < max_len:
        ids.extend([vocab[PAD_TOKEN]] * (max_len - len(ids)))
    return ids


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        token_ids = encode_text(self.texts[index], self.vocab, self.max_len)
        return torch.LongTensor(token_ids), torch.LongTensor([self.labels[index]]).squeeze(0)
