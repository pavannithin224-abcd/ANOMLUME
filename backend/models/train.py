"""Training loop and loss for the sequence LM.

The loss is the per-token cross-entropy, summed over a sequence's targets, weighted by the
sequence multiplicity, and normalised by total weighted token count. This equals the mean-per-token
cross-entropy over the fully duplicated dataset (tested), so training on distinct sequences with
weights is identical in objective but far cheaper. Early stopping uses the weighted NLL on
validation NORMAL sequences only (no anomaly labels needed to train).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from backend.models.dataset import SequenceDataset, collate
from backend.models.lstm import SeqLM


def weighted_token_loss(logits, targets, seq_weights, pad_id: int = 0):
    """Return (scalar loss, total real-token count). Loss = Σ w·tokenCE / Σ w·n_tokens."""
    b, length, v = logits.shape
    tok = nn.functional.cross_entropy(
        logits.reshape(-1, v), targets.reshape(-1), ignore_index=pad_id, reduction="none"
    ).reshape(b, length)
    mask = (targets != pad_id).float()
    per_seq = (tok * mask).sum(dim=1)  # summed NLL per sequence
    n_tokens = mask.sum(dim=1)
    denom = (seq_weights * n_tokens).sum()
    loss = (seq_weights * per_seq).sum() / denom.clamp_min(1.0)
    return loss, int(n_tokens.sum().item())


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TrainConfig:
    vocab_size: int
    emb: int = 64
    hidden: int = 128
    layers: int = 1
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 60
    patience: int = 5
    grad_clip: float = 1.0
    seed: int = 42
    threads: int = 4


@dataclass
class History:
    train_loss: list = field(default_factory=list)
    val_nll: list = field(default_factory=list)
    best_epoch: int = -1
    best_val_nll: float = float("inf")
    seconds: float = 0.0


def _val_nll(model, val_seqs, val_weights, vocab_size, batch_size) -> float:
    model.eval()
    ds = SequenceDataset(val_seqs, val_weights, vocab_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    num = den = 0.0
    with torch.no_grad():
        for inp, tgt, lengths, w in loader:
            loss, _ = weighted_token_loss(model(inp, lengths), tgt, w)
            num += loss.item() * (w * (tgt != 0).sum(dim=1)).sum().item()
            den += (w * (tgt != 0).sum(dim=1)).sum().item()
    return num / max(den, 1.0)


def train_model(
    train_seqs, train_weights, val_normal_seqs, val_normal_weights, cfg: TrainConfig
) -> tuple[SeqLM, History]:
    """Train with early stopping on validation-normal weighted NLL. Deterministic for a seed."""
    torch.set_num_threads(cfg.threads)
    set_seed(cfg.seed)
    model = SeqLM(cfg.vocab_size, cfg.emb, cfg.hidden, cfg.layers, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    ds = SequenceDataset(train_seqs, train_weights, cfg.vocab_size)
    gen = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate, generator=gen
    )

    hist = History()
    best_state = None
    t0 = time.perf_counter()
    for epoch in range(cfg.max_epochs):
        model.train()
        ep = 0.0
        for inp, tgt, lengths, w in loader:
            opt.zero_grad()
            loss, _ = weighted_token_loss(model(inp, lengths), tgt, w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            ep += loss.item()
        hist.train_loss.append(ep / max(len(loader), 1))
        vnll = _val_nll(model, val_normal_seqs, val_normal_weights, cfg.vocab_size, cfg.batch_size)
        hist.val_nll.append(vnll)
        if vnll < hist.best_val_nll - 1e-6:
            hist.best_val_nll = vnll
            hist.best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - hist.best_epoch >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist.seconds = time.perf_counter() - t0
    return model, hist
