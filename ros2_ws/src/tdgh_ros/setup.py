from glob import glob

from setuptools import setup

package_name = "tdgh_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Group 20",
    maintainer_email="group20@example.com",
    description="ROS 2 nodes for Think, Drive, or Go Home? (thin wrappers around core/)",
    license="MIT",
    entry_points={
        "console_scripts": [
            f"{n} = tdgh_ros.{n}:main"
            for n in ("frontier_node", "object_node", "planner_node", "localization_node",
                      "battery_node", "llm_node", "policy_node", "mission_node", "episode_logger_node")
        ],
    },
)
