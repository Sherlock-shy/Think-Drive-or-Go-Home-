# Published from one map snapshot.
std_msgs/Header header

# Safe approach targets, not the original boundary cells.
Frontier[] frontiers

# Number of boundary groups before clearance filtering.
uint32 raw_frontier_count

# False means the detection status is unavailable.
bool detection_valid
