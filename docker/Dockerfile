# Pinned ROS 2 Jazzy + Gazebo Harmonic + TurtleBot3 + slam_toolbox + Nav2 image.
#
# Why Jazzy and not Humble: on arm64 (Apple Silicon) Humble has no Gazebo
# or turtlebot3_gazebo packages, while Jazzy ships the full stack natively.
# The same image also builds on amd64 (Linux/Windows teammates).
#
# What is pinned:
#   - Ubuntu 24.04 base image, by digest
#   - every ROS / Gazebo package, through the dated ROS snapshot repo
#     (snapshots.ros.org/jazzy/<date>), so a rebuild gets the same versions
#   - the Python packages in docker/requirements.txt
# Plain Ubuntu packages (mesa, VNC, ...) still come from noble-updates.
#
# To move to a newer snapshot: change ROS_SNAPSHOT, rebuild, run the smoke
# test in docs/ros_setup.md, then commit.

FROM ubuntu:noble@sha256:2198e4c65076e9cb0b3d695219df667c0e3b0072da64ca3c2648aca17dcecaf5

ARG ROS_SNAPSHOT=2026-10-05
# Key that signs snapshots.ros.org (checked against its Release.gpg).
ARG ROS_SNAPSHOT_KEY=4B63CF8FDE49746E98FA01DDAD19BAB3CBF125EA

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    ROS_DISTRO=jazzy \
    TURTLEBOT3_MODEL=waffle \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1

# Base tools and the snapshot ROS apt source.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg locales tzdata software-properties-common \
    && add-apt-repository -y universe \
    && mkdir -p /etc/apt/keyrings \
    && gpg --batch --keyserver hkps://keyserver.ubuntu.com --recv-keys "${ROS_SNAPSHOT_KEY}" \
    && gpg --batch --export "${ROS_SNAPSHOT_KEY}" > /etc/apt/keyrings/ros-snapshots.gpg \
    && echo "deb [signed-by=/etc/apt/keyrings/ros-snapshots.gpg] http://snapshots.ros.org/jazzy/${ROS_SNAPSHOT}/ubuntu noble main" \
        > /etc/apt/sources.list.d/ros2-snapshot.list \
    && rm -rf /var/lib/apt/lists/*

# ROS 2 + simulator + SLAM + navigation.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-desktop \
        ros-jazzy-ros-gz \
        ros-jazzy-turtlebot3-gazebo \
        ros-jazzy-turtlebot3-description \
        ros-jazzy-turtlebot3-msgs \
        ros-jazzy-turtlebot3-teleop \
        ros-jazzy-turtlebot3-navigation2 \
        ros-jazzy-slam-toolbox \
        ros-jazzy-navigation2 \
        ros-jazzy-nav2-bringup \
        ros-jazzy-nav2-simple-commander \
        ros-jazzy-rmw-cyclonedds-cpp \
        ros-jazzy-tf-transformations \
        python3-colcon-common-extensions \
        python3-rosdep \
        python3-pip \
        python3-numpy \
        python3-requests \
        python3-pytest \
        ros-dev-tools \
    && rm -rf /var/lib/apt/lists/*

# Browser desktop (noVNC), so Gazebo and RViz show up on a Mac without XQuartz.
RUN apt-get update && apt-get install -y --no-install-recommends \
        xvfb x11vnc novnc websockify fluxbox xterm \
        mesa-utils libgl1-mesa-dri \
    && rm -rf /var/lib/apt/lists/*

# Python deps for core/ (DQN etc.). numpy comes from apt (ROS is built against it).
# --ignore-installed: apt-installed Python packages (e.g. typing_extensions) have
# no pip RECORD file, so pip cannot uninstall them. This installs the pinned
# versions over them instead of failing.
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip3 install --ignore-installed --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# Software rendering: there is no GPU passthrough on Docker for Mac.
ENV LIBGL_ALWAYS_SOFTWARE=1 \
    QT_X11_NO_MITSHM=1 \
    DISPLAY=:1 \
    PYTHONPATH=/ws/repo

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY docker/start-desktop.sh /usr/local/bin/start-desktop.sh
RUN chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/start-desktop.sh \
    && echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc \
    && echo '[ -f /ws/repo/ros2_ws/install/setup.bash ] && source /ws/repo/ros2_ws/install/setup.bash' >> /root/.bashrc

WORKDIR /ws/repo
EXPOSE 6080
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]