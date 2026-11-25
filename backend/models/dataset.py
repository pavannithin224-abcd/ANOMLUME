"""Sequence datasets for the full-prefix LSTM language model.

A block's token sequence ``x = (x_1..x_n)`` (ids from Stage 1: PAD 0, UNK 1, events 2..) becomes
input ``[BOS, x_1..x_n]`` and target ``[x_1..x_n, EOS]`` so every event, including the first, is
predicted from its left context and the block end (EOS) is modelled too. Training uses DISTINCT
sequences with multiplicity weights (same objective as all duplicated blocks, far cheaper).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import Dataset


def special_ids(vocab_size: int) -> dict:
    """PAD/UNK come from Stage 1 (0,1); EOS and BOS extend the vocabulary for the LM."""
    return {
        "pad": 0,
        "unk": 1,
        "eos": vocab_size,  # one past the Stage-1 ids
        "bos": vocab_size + 1,
        "num_embeddings": vocab_size + 2,
    }


class SequenceDataset(Dataset):
    def __init__(self, seqs: Sequence[Sequence[int]], weights: Sequence[float], vocab_size: int):
        if len(seqs) != len(weights):
            raise ValueError("seqs and weights length mismatch")
        self.s = special_ids(vocab_size)
        self.seqs = [tuple(int(t) for t in s) for s in seqs]
        self.weights = [float(w) for w in weights]

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, i: int):
        x = self.seqs[i]
        inp = torch.tensor([self.s["bos"], *x], dtype=torch.long)
        tgt = torch.tensor([*x, self.s["eos"]], dtype=torch.long)
        return inp, tgt, self.weights[i]


def collate(batch):
    """Right-pad inputs/targets with PAD=0; return (input, target, lengths, weights)."""
    inps, tgts, ws = zip(*batch, strict=True)
    lengths = torch.tensor([len(t) for t in inps], dtype=torch.long)
    maxlen = int(lengths.max())
    bi = torch.zeros(len(batch), maxlen, dtype=torch.long)
    bt = torch.zeros(len(batch), maxlen, dtype=torch.long)
    for k, (i, t) in enumerate(zip(inps, tgts, strict=True)):
        bi[k, : len(i)] = i
        bt[k, : len(t)] = t
    return bi, bt, lengths, torch.tensor(ws, dtype=torch.float32)
