"""Independent verification of Stage 1 step 6 outputs. Uses DuckDB SQL only (does not reuse the
split/vocab code) and cross-checks against the raw label CSV. Exit code 1 if any check fails."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb

S = "datasets/processed/sequences.parquet"
V = "datasets/processed/vocab.json"
M = "datasets/processed/splits_manifest.json"
L = "datasets/raw/anomaly_label.csv"

con = duckdb.connect()
con.execute("SET memory_limit='3GB'")
vocab = json.loads(Path(V).read_text())
man = json.loads(Path(M).read_text())
fails = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global fails
    fails += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def q1(sql: str):
    return con.execute(sql).fetchone()[0]


n = q1(f"select count(*) from '{S}'")
check(
    "575,061 rows, one per block",
    n == 575061 and q1(f"select count(distinct block_id) from '{S}'") == n,
    str(n),
)
check(
    "splits are exactly {train,val,test}",
    {r[0] for r in con.execute(f"select distinct split from '{S}'").fetchall()}
    == {"train", "val", "test"},
)
check(
    "labels equal raw CSV (0 mismatches)",
    q1(
        f"select count(*) from '{S}' s join read_csv('{L}', header=true, columns={{'BlockId':'VARCHAR','Label':'VARCHAR'}}) l "
        f"on s.block_id=l.BlockId where s.label <> (case l.Label when 'Anomaly' then 1 else 0 end)"
    )
    == 0,
)
check("anomalous blocks = 16,838", q1(f"select sum(label) from '{S}'") == 16838)

# counts per split x class from first principles (round half up)
for lab, total in ((0, 558223), (1, 16838)):
    tr = int(total * 0.7 + 0.5)
    va = int(total * 0.1 + 0.5)
    want = {"train": tr, "val": va, "test": total - tr - va}
    got = dict(
        con.execute(f"select split, count(*) from '{S}' where label={lab} group by 1").fetchall()
    )
    check(f"stratified counts label={lab}", got == want, str(got))

check(
    "fit_eligible == train AND normal",
    q1(f"select count(*) from '{S}' where fit_eligible <> (split='train' and label=0)") == 0,
)
check(
    "zero anomalous blocks fit_eligible",
    q1(f"select count(*) from '{S}' where fit_eligible and label=1") == 0,
)
check(
    "fit_eligible count = 390,756", q1(f"select count(*) from '{S}' where fit_eligible") == 390756
)

# vocabulary: exactly the events occurring in fit_eligible blocks
fit_events = sorted(
    r[0]
    for r in con.execute(
        f"select distinct unnest(event_ids) from '{S}' where fit_eligible"
    ).fetchall()
)
voc_events = [e["event_id"] for e in vocab["events"]]
check(
    "vocab == events of fit_eligible blocks only",
    voc_events == fit_events,
    f"{len(fit_events)} events, size={vocab['size']}",
)
check(
    "vocab token ids contiguous from 2",
    [e["token_id"] for e in vocab["events"]] == list(range(2, 2 + len(fit_events))),
)
con.execute("create table vocab(event_id int, token_id int)")
con.executemany(
    "insert into vocab values (?,?)", [(e["event_id"], e["token_id"]) for e in vocab["events"]]
)
bad = q1(
    f"select count(*) from (select unnest(event_ids) e, unnest(token_ids) t from '{S}') x "
    "left join vocab v on x.e=v.event_id where x.t <> coalesce(v.token_id, 1)"
)
check("every token = vocab map (unseen -> UNK=1), 0 errors", bad == 0)
check(
    "PAD (0) never appears in token_ids",
    q1(f"select count(*) from (select unnest(token_ids) t from '{S}') where t=0") == 0,
)

# sequence integrity
check(
    "list lengths agree with n_events",
    q1(
        f"select count(*) from '{S}' where len(event_ids)<>n_events or len(token_ids)<>n_events or len(line_nos)<>n_events or len(timestamps)<>n_events"
    )
    == 0,
)
check(
    "timestamps non-decreasing inside every block",
    q1(f"select count(*) from '{S}' where list_sort(timestamps) <> timestamps") == 0,
)
check(
    "t_start/t_end consistent",
    q1(
        f"select count(*) from '{S}' where t_start <> timestamps[1] or t_end <> timestamps[len(timestamps)]"
    )
    == 0,
)
check(
    "every log line used exactly once (11,175,629 unique line_nos)",
    q1(f"select count(distinct l) from (select unnest(line_nos) l from '{S}')") == 11175629
    and q1(f"select sum(n_events) from '{S}'") == 11175629,
)

# manifest
digest = q1(
    f"select sha256(string_agg(block_id || ',' || split, chr(10) order by block_id)) from '{S}'"
)
check("split_digest recomputed in SQL == manifest", digest == man["split_digest"], digest[:16])

print("\nHONEST-BASELINE NUMBERS (exact-sequence lookup against fit_eligible normal sequences):")
for s in ("val", "test"):
    r = con.execute(
        f"with t as (select distinct seq_hash h from '{S}' where fit_eligible) "
        f"select label, count(*), sum((h in (select h from t))::int) from (select label, seq_hash h from '{S}' where split='{s}') group by label order by label"
    ).fetchall()
    (_, nn, nk), (_, na, ak) = r
    fpr = 100 * (nn - nk) / nn
    rec = 100 * (na - ak) / na
    prec = (na - ak) / ((na - ak) + (nn - nk))
    f1 = 2 * prec * (rec / 100) / (prec + rec / 100)
    print(
        f"  {s}: FPR={fpr:.2f}%  recall={rec:.2f}%  precision={100 * prec:.2f}%  F1={f1:.4f}   (normal {nn:,}, anomalous {na:,})"
    )

print(f"\n{'ALL CHECKS PASSED' if not fails else str(fails) + ' CHECK(S) FAILED'}")
sys.exit(1 if fails else 0)
