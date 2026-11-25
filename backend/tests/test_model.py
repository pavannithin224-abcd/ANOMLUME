"""Tests for the sequence dataset and the full-prefix LSTM language model (Stage 2.4, part A)."""

from __future__ import annotations

import torch

from backend.models.dataset import SequenceDataset, collate, special_ids
from backend.models.lstm import SeqLM
from backend.models.train import weighted_token_loss


def test_special_ids_layout():
    s = special_ids(vocab_size=21)  # pad0 unk1 events2..20
    assert s["pad"] == 0 and s["unk"] == 1
    assert s["eos"] == 21 and s["bos"] == 22
    assert s["num_embeddings"] == 23


def test_dataset_builds_input_target_with_bos_eos():
    ds = SequenceDataset([(2, 3, 4)], weights=[1.0], vocab_size=21)
    inp, tgt, w = ds[0]
    assert inp.tolist() == [22, 2, 3, 4]  # BOS then events
    assert tgt.tolist() == [2, 3, 4, 21]  # events then EOS
    assert w == 1.0


def test_collate_right_pads_and_reports_lengths():
    ds = SequenceDataset([(2, 3, 4), (2, 5)], weights=[2.0, 1.0], vocab_size=21)
    inp, tgt, lengths, w = collate([ds[0], ds[1]])
    assert inp.shape == tgt.shape == (2, 4)
    assert lengths.tolist() == [4, 3]
    assert inp[1].tolist() == [22, 2, 5, 0]  # PAD fill
    assert tgt[1].tolist() == [2, 5, 21, 0]
    assert w.tolist() == [2.0, 1.0]


def test_model_forward_shape_and_pad_target_ignored():
    torch.manual_seed(0)
    m = SeqLM(vocab_size=21, emb=16, hidden=32)
    ds = SequenceDataset([(2, 3, 4), (2, 5)], weights=[1, 1], vocab_size=21)
    inp, tgt, lengths, w = collate([ds[0], ds[1]])
    logits = m(inp, lengths)
    assert logits.shape == (2, 4, 23)
    loss, ntok = weighted_token_loss(logits, tgt, w, pad_id=0)
    assert torch.isfinite(loss)
    assert ntok == 7  # 4 + 3 real targets, PAD excluded


def test_weighted_unique_loss_equals_duplicated_data_loss():
    """Core correctness: weighting unique sequences by multiplicity == training on duplicates."""
    torch.manual_seed(0)
    m = SeqLM(vocab_size=21, emb=16, hidden=32)
    m.eval()  # disable dropout: the equivalence is about the deterministic objective
    seqs = [(2, 3, 4), (2, 5, 5, 6)]
    # unique with weights [3, 1]
    du = SequenceDataset(seqs, weights=[3.0, 1.0], vocab_size=21)
    iu, tu, lu, wu = collate([du[0], du[1]])
    loss_u, _ = weighted_token_loss(m(iu, lu), tu, wu, pad_id=0)
    # duplicated: seq0 x3, seq1 x1, all weight 1
    dup = SequenceDataset([seqs[0]] * 3 + [seqs[1]], weights=[1.0] * 4, vocab_size=21)
    items = [dup[i] for i in range(4)]
    idp, tdp, ldp, wdp = collate(items)
    loss_d, _ = weighted_token_loss(m(idp, ldp), tdp, wdp, pad_id=0)
    assert torch.allclose(loss_u, loss_d, atol=1e-6)


def test_weighted_loss_gradient_matches_duplicated():
    torch.manual_seed(1)
    seqs = [(2, 3, 4), (2, 5, 6)]

    def grad_of(dataset_items, model):
        model.zero_grad()
        inp, tgt, lengths, w = collate(dataset_items)
        loss, _ = weighted_token_loss(model(inp, lengths), tgt, w, pad_id=0)
        loss.backward()
        return model.fc.weight.grad.clone()

    m = SeqLM(vocab_size=21, emb=16, hidden=32)
    m.eval()  # dropout off: deterministic gradient comparison
    du = SequenceDataset(seqs, weights=[2.0, 1.0], vocab_size=21)
    g_unique = grad_of([du[0], du[1]], m)
    dup = SequenceDataset([seqs[0]] * 2 + [seqs[1]], weights=[1.0] * 3, vocab_size=21)
    g_dup = grad_of([dup[0], dup[1], dup[2]], m)
    assert torch.allclose(g_unique, g_dup, atol=1e-6)


def test_model_can_memorize_and_scores_novelty_higher():
    """A short training run must drive down NLL on trained sequences and keep it high on a
    never-seen permutation -> proves the model learns order, not just frequencies."""
    torch.manual_seed(0)
    train_seqs = [(2, 3, 4, 5), (2, 3, 6, 5), (2, 7, 4, 5)]
    ds = SequenceDataset(train_seqs, weights=[1.0] * 3, vocab_size=21)
    items = [ds[i] for i in range(3)]
    m = SeqLM(vocab_size=21, emb=16, hidden=32)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    for _ in range(300):
        opt.zero_grad()
        inp, tgt, lengths, w = collate(items)
        loss, _ = weighted_token_loss(m(inp, lengths), tgt, w, pad_id=0)
        loss.backward()
        opt.step()

    from backend.models.detector import sequence_scores

    seen = sequence_scores(m, [(2, 3, 4, 5)], vocab_size=21)[0]
    novel = sequence_scores(m, [(5, 4, 3, 2)], vocab_size=21)[0]  # reversed, never trained
    assert seen["mean_nll"] < novel["mean_nll"]
    assert seen["max_nll"] < novel["max_nll"]


def test_fast_block_scores_match_sequence_scores():
    import numpy as np

    from backend.models.detector import block_score, fast_block_scores, sequence_scores

    torch.manual_seed(0)
    m = SeqLM(vocab_size=21, emb=16, hidden=32)
    m.eval()
    seqs = [(2, 3, 4, 5), (2, 5), (2, 3, 6, 6, 5), (7, 8)]
    slow = sequence_scores(m, seqs, vocab_size=21)
    fast = fast_block_scores(m, seqs, vocab_size=21)
    for agg in ("max", "mean", "sum", "mean_top3", "miss_top1", "miss_top3"):
        assert np.allclose(fast[agg], block_score(slow, agg), atol=1e-5), agg
