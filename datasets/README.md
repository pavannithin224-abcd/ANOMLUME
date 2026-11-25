# ANOMLUME Datasets

Raw datasets are **not** committed to git (see `.gitignore`). Download them with `scripts/download_hdfs.py`.

## Primary: HDFS v1 (LogHub)
- Source record: Zenodo DOI 10.5281/zenodo.8196385 (LogHub, ISSRE 2023).
- File: `HDFS_v1.zip` — 186,645,559 bytes — md5 `76a24b4d9a6164d543fb275f89773260`.
- Direct: https://zenodo.org/api/records/8196385/files/HDFS_v1.zip/content
- Contents used: `HDFS.log` (raw log, ~1.5 GB) and `anomaly_label.csv` (BlockId, Label).
- Expected scale: 11,175,629 lines, 575,061 blocks, 16,838 anomalous (2.93%).

## License / attribution (REQUIRED)
The Zenodo record is marked CC-BY-4.0. LogHub additionally states the datasets are freely
available for research or academic work, on condition that any use or distribution references the
LogHub repository (https://github.com/logpai/loghub) and cites the LogHub paper:

> Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu.
> "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics." ISSRE 2023.

This notice must be preserved in any copy. Datasets stay outside the public source repo; we ship
download scripts and attribution only.

## Secondary (optional, later phases)
OpenStack, BGL (57 MB zip), Hadoop (3.4 MB zip) — same Zenodo record. Not required for Stage 1.
