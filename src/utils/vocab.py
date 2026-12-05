"""Caption vocabulary and GloVe initialization."""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"


class Vocabulary:
    def __init__(self) -> None:
        self.itos: list[str] = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}

    @property
    def pad_idx(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def unk_idx(self) -> int:
        return self.stoi[UNK_TOKEN]

    def add_sentence(self, tokens: list[str]) -> None:
        for t in tokens:
            if t not in self.stoi:
                self.stoi[t] = len(self.itos)
                self.itos.append(t)

    def build_from_captions(self, captions: list[str], min_freq: int = 2) -> None:
        counter: Counter[str] = Counter()
        for cap in captions:
            counter.update(cap.lower().split())
        for word, freq in counter.items():
            if freq >= min_freq:
                self.add_sentence([word])

    def encode(self, tokens: list[str]) -> list[int]:
        unk = self.unk_idx
        return [self.stoi.get(t, unk) for t in tokens]

    def __len__(self) -> int:
        return len(self.itos)


def tokenize_caption(caption: str) -> list[str]:
    return caption.lower().strip().split()


def load_glove_embeddings(
    glove_path: Path,
    vocab: Vocabulary,
    embed_dim: int,
) -> torch.Tensor:
    """Return (V, embed_dim) weight matrix; UNK rows left small random if missing."""
    n = len(vocab)
    weights = np.random.normal(scale=0.01, size=(n, embed_dim)).astype(np.float32)
    if not glove_path.exists():
        logger.warning("GloVe file missing at %s; using random initialization", glove_path)
        return torch.from_numpy(weights)

    found = 0
    with glove_path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) < embed_dim + 1:
                continue
            word = parts[0]
            if word in vocab.stoi:
                idx = vocab.stoi[word]
                weights[idx] = np.asarray(parts[1 : embed_dim + 1], dtype=np.float32)
                found += 1
    logger.info("GloVe: initialized %d / %d vocab tokens from %s", found, n, glove_path)
    return torch.from_numpy(weights)
