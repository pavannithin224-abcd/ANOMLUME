"""Stage 2 reconnaissance (read-only): measures facts the Stage 2 plan depends on.

Uses only datasets/processed/sequences.parquet. Answers:
 1. block-length distribution (window sizes, padding),
 2. how many UNIQUE (context -> next event) training pairs exist (training cost),
 3. does ORDER matter on HDFS? exact-sequence vs multiset vs set lookup,
 4. non-neural order-aware baselines: unseen n-gram membership (n = 2, 3, 4).
All 'fit' statistics come from fit_eligible blocks only; val/test are only scored.
Run: PYTHONPATH=. uv run python scripts/stage2_recon.py
"""

from __future__ import annotations

import duckdb

S = "datasets/processed/sequences.parquet"
con = duckdb.connect()
con.execute("SET memory_limit='3GB'")


def q(sql: str):
    return con.execute(sql).fetchall()


print("== 1. block length (n_events) ==")
for lab, name in ((0, "normal"), (1, "anomalous")):
    r = q(
        f"select min(n_events), quantile_cont(n_events,0.5), quantile_cont(n_events,0.95), "
        f"quantile_cont(n_events,0.99), max(n_events), avg(n_events), "
        f"avg((n_events>10)::int), avg((n_events>20)::int) from '{S}' where label={lab}"
    )[0]
    print(
        f"  {name:9s} min={r[0]} p50={r[1]:.0f} p95={r[2]:.0f} p99={r[3]:.0f} max={r[4]} "
        f"mean={r[5]:.1f}  share>10={r[6]:.1%}  share>20={r[7]:.1%}"
    )

# distinct sequences per (split,label) with multiplicity
rows = q(f"select split, label, fit_eligible, token_ids, count(*) from '{S}' group by all")
print(f"\ndistinct (split,label,sequence) rows: {len(rows):,}")

fit_seqs = {}
for split, label, fit, toks, n in rows:
    if fit:
        fit_seqs[tuple(toks)] = fit_seqs.get(tuple(toks), 0) + n
print(
    f"distinct fit_eligible sequences: {len(fit_seqs):,} covering {sum(fit_seqs.values()):,} blocks"
)

print("\n== 2. unique (context -> next) training pairs (left-padded with PAD=0) ==")
for h in (5, 10, 20):
    for eos in (False, True):
        pairs: dict = {}
        for seq, w in fit_seqs.items():
            s = (0,) * h + seq
            targets = list(range(h, len(s))) + ([len(s)] if eos else [])
            for t in targets:
                tgt = s[t] if t < len(s) else 99  # 99 = EOS marker
                key = (s[t - h : t], tgt)
                pairs[key] = pairs.get(key, 0) + w
        tot = sum(pairs.values())
        print(
            f"  h={h:2d} eos={eos!s:5s}: unique pairs={len(pairs):7,}  total weighted windows={tot:,}"
        )

print(
    "\n== 3. does ORDER matter?  lookup baselines (flag block iff key NOT seen in fit_eligible) =="
)


def metrics(flag_fn, name):
    for split in ("val", "test"):
        tp = fp = fn = tn = 0
        for sp, label, fit, toks, n in rows:
            if sp != split:
                continue
            f = flag_fn(tuple(toks))
            if label == 1:
                tp, fn = (tp + n, fn) if f else (tp, fn + n)
            else:
                fp, tn = (fp + n, tn) if f else (fp, tn + n)
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        print(
            f"  {name:26s} {split:4s} FPR={100 * fp / (fp + tn):6.3f}%  recall={100 * rec:6.2f}%  "
            f"prec={100 * prec:6.2f}%  F1={f1:.4f}  (FP={fp:,} FN={fn:,})"
        )


seen_seq = set(fit_seqs)
seen_multiset = {tuple(sorted(s)) for s in fit_seqs}
seen_set = {tuple(sorted(set(s))) for s in fit_seqs}
metrics(lambda s: s not in seen_seq, "exact sequence")
metrics(lambda s: tuple(sorted(s)) not in seen_multiset, "multiset (counts, no order)")
metrics(lambda s: tuple(sorted(set(s))) not in seen_set, "set of events (no order)")

print("\n== 4. unseen n-gram membership (order-aware, non-neural) ==")
for n in (2, 3, 4):
    grams = set()
    for seq in fit_seqs:
        s = (0,) * (n - 1) + seq + (99,)
        grams.update(zip(*(s[i:] for i in range(n)), strict=False))

    def flag(seq, n=n, grams=grams):
        s = (0,) * (n - 1) + seq + (99,)
        return any(g not in grams for g in zip(*(s[i:] for i in range(n)), strict=False))

    metrics(flag, f"unseen {n}-gram (w/ EOS)")

print("\n== 5. slices of the TEST anomalies ==")
tot = unk = 0
unk_only_missed_by_seq = 0
for sp, label, fit, toks, n in rows:
    if sp == "test" and label == 1:
        tot += n
        if 1 in toks:
            unk += n
print(
    f"  test anomalies={tot:,}; containing an UNK event={unk:,} ({unk / tot:.1%}); "
    f"'order-only' (all events known)={tot - unk:,} ({(tot - unk) / tot:.1%})"
)

print(
    "\n== 6. length rule and NOVELTY LEVELS (what each block looks like vs fit_eligible normals) =="
)
lens = q(f"select min(n_events), max(n_events) from {chr(39)}{S}{chr(39)} where fit_eligible")[0]
print(f"  fit_eligible length range: {lens[0]}..{lens[1]}")
metrics(lambda s: not (lens[0] <= len(s) <= lens[1]), "length outside train range")
known_events = {t for s in fit_seqs for t in s}
from collections import Counter

lv_names = {
    0: "L0 exact sequence seen",
    1: "L1 same counts, new order",
    2: "L2 known events, new counts",
    3: "L3 contains unseen event",
}


def level(seq):
    if seq in seen_seq:
        return 0
    if tuple(sorted(seq)) in seen_multiset:
        return 1
    if all(t in known_events for t in seq):
        return 2
    return 3


for split in ("val", "test"):
    c = {0: Counter(), 1: Counter()}
    for sp, label, fit, toks, n in rows:
        if sp == split:
            c[label][level(tuple(toks))] += n
    print(
        f"  {split}: "
        + " | ".join(f"{lv_names[k][:2]} normal={c[0][k]:,} anom={c[1][k]:,}" for k in range(4))
    )
