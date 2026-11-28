# HDFS Blocks, Block Reports and Corruption

Source: compiled and paraphrased from the Apache Hadoop HDFS documentation (HDFS Architecture,
HDFS Commands Guide), Apache License 2.0. For diagnostic reference inside ANOMLUME.

## Blocks and block IDs

A file in HDFS is split into one or more blocks (128 MB by default). Each block is identified by a
block ID and is stored as a replica on one or more DataNodes. In HDFS logs, operations on a given
block are grouped by its block ID (for example blk_-1608999687919862906), which is why log analysis
commonly reconstructs the ordered sequence of events for each block.

## Block reports and addStoredBlock

Each DataNode periodically sends a block report listing every replica it holds. When the NameNode
learns of a newly stored replica it records it via an internal addStoredBlock operation. A healthy
block lifecycle in the logs is: allocate, write to the pipeline, receive on each DataNode, and
register the stored replica on the NameNode. Missing or out-of-order steps in this sequence are a
signal that the block was not written or reported as expected.

## Corrupt replicas and data integrity

HDFS computes a checksum of each block when it is written and stores the checksum separately. When a
client reads a block it verifies the checksum; if verification fails, the client can request the block
from another DataNode and the corrupt replica is reported to the NameNode. The NameNode then schedules
a fresh replica from a good copy. A rise in checksum errors points to failing disks or memory on a
DataNode.

## Invalidation and block deletion

When a block no longer needs to be stored (file deleted, replica in excess, or replica corrupt) the
NameNode adds it to an invalidation set and instructs the holding DataNode to delete the replica on
its next heartbeat. The log sequence for deletion therefore shows the NameNode decision followed by
the DataNode removing the block. A deletion that is logged without the expected preceding allocation
and write can indicate a block whose lifecycle is incomplete.

## Missing blocks and fsck

The fsck utility reports the health of the file system, including missing, corrupt, under-replicated,
and over-replicated blocks. A block reported as missing means the NameNode believes no live replica
exists. Missing blocks commonly follow the simultaneous loss of all DataNodes that held a block, and
they prevent the affected files from being read until a replica is recovered.
