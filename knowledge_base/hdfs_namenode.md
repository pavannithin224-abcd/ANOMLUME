# HDFS NameNode, Namespace and Safemode

Source: compiled and paraphrased from the Apache Hadoop HDFS documentation (HDFS Architecture,
HDFS Users Guide), Apache License 2.0. For diagnostic reference inside ANOMLUME.

## NameNode responsibilities

The NameNode is the master server that manages the file system namespace and regulates access to
files by clients. It executes file system namespace operations like opening, closing, and renaming
files and directories, and it determines the mapping of blocks to DataNodes. The DataNodes are
responsible for serving read and write requests from clients and for block creation, deletion, and
replication upon instruction from the NameNode.

## The file system namespace and metadata persistence

HDFS supports a traditional hierarchical file organization. The NameNode maintains the namespace;
any change to the namespace or its properties is recorded by the NameNode in a transaction log called
the EditLog. The entire file system namespace, including the mapping of blocks to files and file
system properties, is stored in a file called the FsImage. Corruption or loss of these files is a
serious failure, which is why the NameNode can be configured to keep multiple copies.

## Safemode on startup

On startup the NameNode enters Safemode, a read-only state in which the file system does not allow any
modifications and block replication does not occur. The NameNode collects block reports from DataNodes
and leaves Safemode automatically once a configured threshold of blocks has reached its minimum
replication. An administrator can also enter or leave Safemode manually with dfsadmin -safemode. A
cluster unexpectedly remaining in Safemode usually indicates missing or under-replicated blocks.

## Secondary NameNode and checkpointing

The Secondary NameNode (or Checkpoint Node) periodically merges the FsImage with the EditLog to bound
the size of the edit log and produce a new checkpoint. This is not a hot standby; it does not take
over on NameNode failure. If checkpointing stops, the EditLog grows without bound and NameNode restart
times increase, which can appear as long startup or memory pressure in the logs.

## Delegation tokens and access

HDFS supports secure access using delegation tokens, which can be fetched with the fetchdt utility and
used by clients and tasks to authenticate to the NameNode. Authentication or permission failures in
the logs (for example access-control exceptions) relate to the permissions model and token validity
rather than to block-level storage faults.
