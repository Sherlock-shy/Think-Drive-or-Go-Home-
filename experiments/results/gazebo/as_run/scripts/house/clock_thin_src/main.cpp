// Pass on at most one clock message per 10 ms of simulated time (/clock_raw -> /clock).
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  auto n = std::make_shared<rclcpp::Node>("clock_thin");
  auto pub = n->create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::QoS(10));
  int64_t last = -1;
  auto sub = n->create_subscription<rosgraph_msgs::msg::Clock>("/clock_raw", rclcpp::QoS(10).best_effort(),
    [&](const rosgraph_msgs::msg::Clock & m) {
      int64_t t = int64_t(m.clock.sec) * 1000000000LL + m.clock.nanosec;
      if (last < 0 || t < last || t - last >= 10000000LL) { last = t; pub->publish(m); }
    });
  rclcpp::spin(n);
  return 0;
}
