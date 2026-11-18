# Published on /tdgh/frontiers by frontier_node every time /map updates.
# Order: as returned by core.frontier.detect_frontiers (no ranking implied).
std_msgs/Header header         # frame_id "map", stamp of the /map it was computed from
Frontier[] frontiers
