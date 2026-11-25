"""Scoring and per-event explanations from a trained SeqLM.

For each block we compute, at every target position, the negative log-probability of the actual
next token (the DeepLog anomaly score S_t = -log P(e_t | context)) and the model's top-k candidate
predictions. Block-level scores aggregate the per-position NLLs several ways so the evaluation can
pick the best aggregation on validation. The per-event detail is what the UI's explainability
panel (differentiator D1) will show.
"""

from __future__ import annotations

import torch

from backend.models.dataset import SequenceDataset, collate, special_ids


def _batches(seqs, vocab_size, batch_size):
    ds = SequenceDataset(seqs, [1.0] * len(seqs), vocab_size)
    for start in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
        yield start, collate(items)


@torch.no_grad()
def sequence_scores(model, seqs, vocab_size: int, top_k: int = 5, batch_size: int = 512) -> list[dict]:
    """Per-block scores with several aggregations of the per-event NLL."""
    model.eval()
    s = special_ids(vocab_size)
    out: list[dict] = [None] * len(seqs)
    for start, (inp, tgt, lengths, _) in _batches(seqs, vocab_size, batch_size):
        logits = model(inp, lengths)
        logp = torch.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [B,L]
        mask = (tgt != s["pad"]).float()
        for b in range(inp.size(0)):
            n = int(mask[b].sum())
            e = nll[b, :n]
            topk = logits[b, :n].topk(top_k, dim=-1).indices  # [n, k]
            # count of positions where the actual token is outside the top-g predictions
            miss = {}
            for g in (1, 2, 3, 5):
                ing = (logits[b, :n].topk(g, dim=-1).indices == tgt[b, :n].unsqueeze(-1)).any(-1)
                miss[f"miss_top{g}"] = int((~ing).sum())
            out[start + b] = {
                "n": n,
                "max_nll": float(e.max()),
                "mean_nll": float(e.mean()),
                "sum_nll": float(e.sum()),
                "mean_top3_nll": float(e.topk(min(3, n)).values.mean()),
                **miss,
                "event_nll": e.tolist(),
                "topk": topk.tolist(),
            }
    return out


def block_score(scores: list[dict], aggregation: str) -> list[float]:
    """Extract one scalar anomaly score per block for a chosen aggregation (higher = anomalous)."""
    if aggregation.startswith("miss_top"):
        return [float(s[aggregation]) for s in scores]
    key = {"max": "max_nll", "mean": "mean_nll", "sum": "sum_nll", "mean_top3": "mean_top3_nll"}[aggregation]
    return [float(s[key]) for s in scores]
