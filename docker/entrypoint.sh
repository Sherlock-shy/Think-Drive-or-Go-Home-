#!/usr/bin/env bash
# Starts the browser desktop (unless HEADLESS=1), sources ROS, runs the command.
set -e

if [ "${HEADLESS:-0}" != "1" ]; then
    /usr/local/bin/start-desktop.sh
fi

# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
if [ -f /ws/repo/ros2_ws/install/setup.bash ]; then
    # shellcheck disable=SC1091
    source /ws/repo/ros2_ws/install/setup.bash
fi

exec "$@"
