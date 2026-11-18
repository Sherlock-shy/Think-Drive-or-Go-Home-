# Published on /tdgh/battery by battery_node. Mirrors core.battery.Battery.
std_msgs/Header header
float32 capacity_wh
float32 remaining_wh
float32 fraction               # remaining_wh / capacity_wh, in [0, 1]
float32 energy_to_dock_wh      # energy to drive from the current pose to the dock; NaN if unknown
float32 distance_to_dock_m     # path length used for energy_to_dock_wh; NaN if unknown
bool depleted
