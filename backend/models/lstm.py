"""DeepLog-style full-prefix LSTM language model over event tokens (CPU)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from backend.models.dataset import special_ids


class SeqLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb: int = 64,
        hidden: int = 128,
        layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        s = special_ids(vocab_size)
        self.num_emb = s["num_embeddings"]
        self.pad_id = s["pad"]
        self.embed = nn.Embedding(self.num_emb, emb, padding_idx=self.pad_id)
        self.lstm = nn.LSTM(
            emb,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, self.num_emb)

    def forward(self, inp: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """inp [B,L] padded -> logits [B,L,num_emb]. Uses packing so PAD never affects outputs."""
        e = self.embed(inp)
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=inp.size(1))
        return self.fc(self.drop(out))
