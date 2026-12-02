# Published on /tdgh/seen_objects by object_node every time /map updates: every cue object
# seen so far, in the order first seen. Never the target and never an object not yet seen.
std_msgs/Header header         # frame_id "map", stamp of the /map it was computed from
SeenObject[] objects
