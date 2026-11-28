# HDFS DataNode Write Pipeline and Failures

Source: compiled and paraphrased from the Apache Hadoop HDFS documentation (HDFS Architecture,
HDFS Users Guide, DataNode Admin Guide), Apache License 2.0. For diagnostic reference inside ANOMLUME.

## The write pipeline

When a client writes data to an HDFS file, the data is written to a pipeline of DataNodes. The client
retrieves a list of DataNodes from the NameNode that will host replicas of the block, then streams
data to the first DataNode, which forwards it to the second, and so on down the pipeline. Each
DataNode in the pipeline acknowledges the packets it receives. A block is not considered complete
until the minimum replication is met.

## writeBlock received exception

A log line containing "writeBlock ... received exception" on a DataNode usually means the connection
to the downstream (mirror) DataNode in the write pipeline was lost, or the mirror DataNode failed
while receiving the block. The client detects the broken pipeline, removes the failed DataNode, and
rebuilds the pipeline with the remaining nodes to continue the write. Repeated occurrences point to a
flaky or overloaded DataNode, or to network problems between DataNodes.

## Heartbeats and dead DataNodes

Each DataNode sends a periodic Heartbeat to the NameNode. If the NameNode stops receiving heartbeats
from a DataNode within a timeout, it marks that DataNode dead and stops forwarding new I/O requests to
it. Blocks that were stored only on the dead DataNode become under-replicated and are scheduled for
re-replication. Clusters of "PacketResponder ... terminating" or interruption messages in DataNode
logs can accompany a node that is shutting down or losing connectivity.

## Disk failure and hot swap

A single DataNode may lose an individual disk without the whole node failing. HDFS can be configured
to tolerate a number of failed volumes before the DataNode shuts itself down. Administrators can add
or replace data volumes on a running DataNode using the hot swap drive feature, reconfiguring the
data directories without restarting the node. Disk failures typically appear as volume errors
followed by re-replication of the affected blocks.

## Connection reset and EOF during transfer

Messages such as "Connection reset by peer" or an unexpected EOFException while receiving a block
indicate the TCP connection carrying block data was interrupted. The receiving DataNode abandons the
partial replica; the NameNode later schedules a fresh replica elsewhere if the block ends up
under-replicated. Transient network issues, DataNode restarts, and overloaded nodes are the common
root causes.
