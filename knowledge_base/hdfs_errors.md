# HDFS Common Exceptions and Log Patterns

Source: compiled and paraphrased from the Apache Hadoop HDFS documentation and common operational
knowledge of HDFS log messages, Apache License 2.0. For diagnostic reference inside ANOMLUME. These
entries describe recurring log patterns and their typical causes; they are explanatory aids, not a
promise about any specific cluster.

## NotReplicatedYetException / could not complete file

A client attempting to add a block or close a file may see "NotReplicatedYetException" or a "could not
complete file" message when the previously written block has not yet reached its minimum replication.
The client retries after a short delay. Persistent occurrences indicate DataNodes are too slow or too
few to meet the minimum replication, often because nodes are down or overloaded.

## Could not obtain block / BlockMissingException

On the read path, "Could not obtain block" or "BlockMissingException" means the client could not read
any live replica of a block from the DataNodes the NameNode listed. Causes include all replica
DataNodes being dead, the replicas being corrupt, or network isolation between the client and the
DataNodes. This is a read-availability failure, distinct from write-pipeline failures.

## Interrupted and PacketResponder termination

DataNode logs frequently contain "PacketResponder ... terminating" as a normal end-of-block event, but
a cluster of "Interrupted" messages alongside abnormal termination can mark a DataNode that is
shutting down, being decommissioned, or losing its connection mid-transfer. Treat the surrounding
sequence, not a single line, as the evidence.

## Slow BlockReceiver / slow writes

"Slow BlockReceiver write packet to mirror" and similar slowness warnings indicate the DataNode took
longer than expected to write or forward a packet. This points to disk or network saturation on that
node. Sustained slowness can cascade into pipeline failures and client retries even when no node is
fully down.

## Exception in receiveBlock / replica abandoned

An "Exception in receiveBlock" entry means a DataNode failed while receiving a block replica and
abandons the partial replica. The NameNode later schedules a replacement replica if the block becomes
under-replicated. Correlate these with upstream pipeline errors on the client or the preceding
DataNode to find the origin of the failure.

## Reading the sequence, not the keyword

HDFS incident investigation is most reliable when the ordered sequence of events for a block is
considered as a whole. A single error keyword can appear in healthy operation, while an unusual
ordering or an unexpected event in an otherwise normal sequence is the stronger signal. This is why
ANOMLUME flags anomalies from the learned event sequence and then retrieves documentation to explain
the specific events involved.
