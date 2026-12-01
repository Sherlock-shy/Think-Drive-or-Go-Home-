# One frontier cluster. Mirrors core.types.Frontier.
geometry_msgs/Point centroid   # map frame, metres
int32 row                      # centroid cell in /map (core.types.Cell = (row, col))
int32 col
int32 size                     # number of frontier cells
string[] nearby_objects        # names of the seen objects near this frontier (object_node)
