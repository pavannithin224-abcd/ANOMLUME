"""Independent verification of Stage 1 step 5 outputs (reads parquet via DuckDB, no pipeline code)."""

import csv

import duckdb

con = duckdb.connect()
con.execute("SET memory_limit='3GB'")
E = "datasets/interim/events.parquet"
T = "datasets/processed/templates.parquet"
M = "datasets/interim/masked_map.parquet"

print("rows            :", con.execute(f"select count(*) from '{E}'").fetchone()[0])
print("distinct blocks :", con.execute(f"select count(distinct block_id) from '{E}'").fetchone()[0])
print(
    "event_id min/max:", con.execute(f"select min(event_id), max(event_id) from '{E}'").fetchone()
)
print("distinct events :", con.execute(f"select count(distinct event_id) from '{E}'").fetchone()[0])
print(
    "line_no unique & sorted:",
    con.execute(
        f"select count(distinct line_no)=count(*), min(line_no), max(line_no) from '{E}'"
    ).fetchone(),
)
print("ts min/max      :", con.execute(f"select min(ts), max(ts) from '{E}'").fetchone())
print(
    "null cells      :",
    con.execute(
        f"select sum((line_no is null)::int + (ts is null)::int + (block_id is null)::int + (event_id is null)::int) from '{E}'"
    ).fetchone()[0],
)

# template counts in templates.parquet must equal actual event counts in events.parquet
bad = con.execute(
    f"select t.event_id, t.count, e.n from '{T}' t left join "
    f"(select event_id, count(*) n from '{E}' group by 1) e using(event_id) where t.count <> e.n or e.n is null"
).fetchall()
print("template count mismatches:", bad)
print("sum(template counts)     :", con.execute(f"select sum(count) from '{T}'").fetchone()[0])
print("masked_map rows          :", con.execute(f"select count(*) from '{M}'").fetchone()[0])

# labels: every block in events has a label and vice versa
with open("datasets/raw/anomaly_label.csv", newline="") as f:
    labels = {r["BlockId"]: r["Label"] for r in csv.DictReader(f)}
blocks = {r[0] for r in con.execute(f"select distinct block_id from '{E}'").fetchall()}
print("events-labels / labels-events:", len(blocks - set(labels)), len(set(labels) - blocks))

print("\nrare-event survival (the reason we chose sim_th 0.9):")
for pat in ("Interrupted.", "terminating"):
    r = con.execute(
        f"select event_id, count, template from '{T}' where template like '%PacketResponder <NUM> for block <BLK> {pat}%'"
    ).fetchall()
    print(" ", pat, "->", [(a, b) for a, b, _ in r])

print("\nevents per event_id, ascending count (rarest first):")
for eid, cnt, tpl in con.execute(
    f"select event_id, count, template from '{T}' order by count asc, event_id"
).fetchall()[:14]:
    print(f"  E{eid:<3}{cnt:>10,}  {tpl[:105]}")
print("\nmost frequent:")
for eid, cnt, tpl in con.execute(
    f"select event_id, count, template from '{T}' order by count desc"
).fetchall()[:6]:
    print(f"  E{eid:<3}{cnt:>10,}  {tpl[:105]}")
