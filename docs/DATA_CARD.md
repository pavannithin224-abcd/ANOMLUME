# Data Card — HDFS v1 (LogHub)

## Source & license
- Dataset: HDFS v1, from LogHub (Zenodo DOI 10.5281/zenodo.8196385), ISSRE 2023.
- `HDFS_v1.zip` md5 `76a24b4d9a6164d543fb275f89773260`; `HDFS.log` 1.47 GB, `anomaly_label.csv`.
- License: freely available for research/academic use; any use/distribution must reference the LogHub
  repo (https://github.com/logpai/loghub) and cite the LogHub paper (Zhu et al., ISSRE 2023). The raw
  data is kept OUT of git; a download script and this attribution are version-controlled.

## Scale
11,175,629 log lines · 575,061 blocks · 16,838 anomalous (2.93%) · 558,223 normal. Verified against
published counts (0 difference). 9 components, 3-day window (2008-11-09 → 2008-11-11).

## Processing (reproducible)
Streaming reader (CRLF-tolerant) → regex block-id grouping (every line has exactly one block) →
content masking (`<BLK> <IP> <PATH> <NUM> <EMAIL> <HEX> <UUID>`; 0 sensitive values survive) →
Drain3 template mining (sim_th 0.9 + PATH masking, chosen so the rare 49-line "Interrupted."
PacketResponder event is NOT merged into the 1.7M "terminating" event). 53 templates. Each block →
one ordered event sequence with original line numbers kept for evidence lineage.

## Splits (leakage-safe)
Unit = block; each block in exactly one split; stratified by label; seed 42; 70/10/20; blocks ordered
canonically before the seeded permutation, so the split is row-order-independent. train 390,756
normal (fit-eligible) + 11,787 anomalous (kept, never fitted); val 55,822/1,684; test 111,645/3,367.
Vocabulary (19 real events + PAD/UNK) built from fit-eligible only; unseen events → UNK. Split digest
`6b90f8f2f67b6ba0` (sha256 of sorted block_id,split).

## Known characteristics that shape evaluation
- 98.3% of normal val/test blocks are exact duplicates of a train-normal sequence → report metrics on
  all blocks AND unique sequences.
- Anomaly novelty levels (test): L0 identical-to-normal 2 · L1 same-counts/new-order 56 ·
  L2 known-events/new-counts 2,548 · L3 unseen-event 761. So HDFS is largely a counting problem;
  only ~1.7% of anomalies require sequence order.
- 2 test anomalies are byte-identical to normal sequences (label noise) → recall ceiling 99.94%.

## Secondary datasets (not used yet)
OpenStack (207k lines), BGL (57 MB zip / 709 MiB), Hadoop — same LogHub record; recommended next to
expose longer-range order where the LSTM should out-separate a count lookup.
