# HDFS Replication and Re-replication

Source: compiled and paraphrased from the Apache Hadoop HDFS documentation (HDFS Architecture,
HDFS Users Guide), Apache License 2.0. For diagnostic reference inside ANOMLUME.

## Block replication factor

HDFS stores each file as a sequence of blocks, and each block is replicated across multiple
DataNodes for fault tolerance. The default replication factor is 3. The NameNode makes all decisions
regarding replication of blocks. It periodically receives a Blockreport from each DataNode in the
cluster; a Blockreport contains the list of all blocks on that DataNode. A block is considered
under-replicated when the number of live replicas is less than its target replication factor.

## Under-replicated blocks and re-replication

The NameNode constantly tracks which blocks need to be replicated and starts replication whenever
necessary. Re-replication may be triggered when a DataNode becomes unavailable, when a replica is
corrupted, when a hard disk on a DataNode fails, or when the replication factor of a file is
increased. When a DataNode stops sending heartbeats, the NameNode marks it dead and schedules
replication of the blocks it held onto other DataNodes. A sudden burst of re-replication activity in
the logs often indicates that one or more DataNodes recently left the cluster.

## Replica placement and rack awareness

For the common case of replication factor 3, HDFS places one replica on the local machine (or a
random DataNode), another replica on a node in a different (remote) rack, and the last replica on a
different node in that same remote rack. This policy reduces inter-rack write traffic and improves
write performance while keeping fault tolerance across racks. Unusual placement decisions in the logs
can accompany rack configuration problems.

## Decrease replication factor

When the replication factor of a file is reduced, the NameNode selects excess replicas that can be
deleted. The next Blockreport transfers this information to the DataNode, which removes the
corresponding blocks and frees the associated disk space. As with file deletes, there may be a time
delay between the completion of the setReplication API call and the appearance of free space in the
cluster.

## Safemode and replication

On startup the NameNode enters a special state called Safemode, during which replication of data
blocks does not occur. The NameNode receives Heartbeat and Blockreport messages from the DataNodes
and checks that each block has a configured minimum number of replicas. After a configurable
percentage of safely replicated blocks checks in, the NameNode exits Safemode and then replicates any
remaining under-replicated blocks. If the cluster is stuck in Safemode, missing or under-replicated
blocks are a common cause.
