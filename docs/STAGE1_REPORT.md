# Stage 1 Inspection Report — HDFS v1

Generated: 2026-11-25. This is a data-only report; no model or splits yet.

## File inventory
| File | Size (bytes) | Note |
|---|---|---|
| HDFS_v1.zip | 186,645,559 | md5 76a24b4d9a6164d543fb275f89773260 ✅ |
| HDFS.log | 1,577,982,906 | raw log, CRLF line endings |
| anomaly_label.csv | 18,637,554 | BlockId,Label — no missing values seen |

## Counts vs expected
| Metric | Expected | Actual | Match |
|---|---|---|---|
| Log lines | 11,175,629 | 11,175,629 | ✅ |
| Labelled blocks | 575,061 | 575,061 | ✅ |
| Anomalous blocks | 16,838 | 16,838 | ✅ |
| Normal blocks | 558,223 | 558,223 | ✅ |
| Unique block IDs in log | 575,061 | 575,061 | ✅ |
| Anomaly rate | 2.93% | 2.93% | ✅ |

All six counts match published LogHub figures exactly.

## Log line format
```
081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010
```
Fields: `yyMMdd HHmmss <pid> <level> <component>: <content>`
Datetime spans: 2008-11-09 20:35 → 2008-11-11 11:16 (3 days).
Line endings: CRLF — the reader must strip `\r`.

## Block ID format
Regex `blk_-?\d+` matches all IDs; can be positive or negative int64.

## Multi-block lines
The "multi-block" grep returned FSDataset lines like:
`Deleting block blk_X file /mnt/hadoop/dfs/data/.../blk_X`
The block ID appears twice (the word and the filename) but refers to the SAME block. True multi-block lines (one line mentioning two distinct blocks) appear rare; the streaming reader will extract all matching IDs and assign the line to each — documented behaviour with minimal effect on sequence stats.

## Components observed
`dfs.DataBlockScanner`, `dfs.DataNode`, `dfs.DataNode$BlockReceiver`, `dfs.DataNode$DataTransfer`,
`dfs.DataNode$DataXceiver`, `dfs.DataNode$PacketResponder`, `dfs.FSDataset`,
`dfs.FSNamesystem`, `dfs.PendingReplicationBlocks$PendingReplicationMonitor`
Expected ~29 Drain3 templates across these 9 component classes.

## Action items for the pipeline
1. Strip `\r` on every line read.
2. Parse datetime as `yyMMdd HHmmss` → epoch seconds (tz-naive, relative timestamps fine for ordering).
3. Regex for block IDs: `r"blk_-?\d+"` — deduplicate per line before assigning.
4. Mask content (block IDs, IPs, ports, hex, long numbers) BEFORE Drain3.
5. After Drain3, cross-check template count against published ~29; document any delta.
