cmake_minimum_required(VERSION 3.8)
project(tdgh_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Frontier.msg"
  "msg/FrontierArray.msg"
  "msg/BatteryStatus.msg"
  "msg/EnergyEvent.msg"
  "msg/Decision.msg"
  "msg/SeenObject.msg"
  "msg/SeenObjectArray.msg"
  "srv/Decide.srv"
  "action/RankFrontiers.action"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
