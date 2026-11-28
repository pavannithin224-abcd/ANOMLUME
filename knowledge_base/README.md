# ANOMLUME Knowledge Base (retrieval corpus)

A small, curated troubleshooting corpus used by ANOMLUME's retrieval + investigation layer to explain
detected HDFS log anomalies with cited evidence.

## Provenance and license
Entries are compiled and paraphrased from the **Apache Hadoop documentation** (HDFS Architecture,
HDFS Users Guide, HDFS Commands Guide, DataNode Admin Guide), which is licensed under the
**Apache License 2.0**, plus common operational knowledge of HDFS log patterns. No text is copied
verbatim at length; each file names the Apache sources it draws from. Apache Hadoop docs:
https://hadoop.apache.org/docs/stable/hadoop-project-dist/hadoop-hdfs/

## Scope
The corpus is intentionally matched to the event types the ANOMLUME detector flags on the HDFS v1
(LogHub) dataset: block replication / under-replication / re-replication, the DataNode write pipeline
and its exceptions, block reports / corruption / deletion, NameNode namespace and Safemode, and common
HDFS exception log patterns.

## Files
- hdfs_replication.md — replication factor, re-replication, placement, decrease-replication, safemode
- hdfs_datanode.md — write pipeline, writeBlock exception, heartbeats, disk failure, connection reset
- hdfs_blocks.md — block IDs, block reports, corruption, invalidation/deletion, missing blocks/fsck
- hdfs_namenode.md — NameNode role, namespace/metadata, safemode, checkpointing, delegation tokens
- hdfs_errors.md — NotReplicatedYet, BlockMissing, PacketResponder, slow BlockReceiver, receiveBlock

## Usage
`scripts/build_corpus.py` chunks these files (preserving source offsets) and indexes them into
`artifacts/retrieval.sqlite` (FTS5 BM25 now; FAISS semantic vectors added at the embedding gate). The
index is rebuildable and gitignored; these source files are version-controlled.
