import os
from glob import glob

from setuptools import find_packages, setup

package_name = "smart_wheelchair_fusion"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*.urdf")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.sdf")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*.rviz")),
        (os.path.join("share", package_name, "scripts"),
         [f for f in glob("scripts/*") if os.path.isfile(f)]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    author="Purama Manoj Kumar, Naveen Naidu",
    maintainer="Purama Manoj Kumar",
    maintainer_email="manojpurama7@users.noreply.github.com",
    description="LiDAR-radar sensor fusion for a smart wheelchair in fog (ROS 2 Jazzy, Gazebo Harmonic).",
    license="MIT",
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "fog_lidar_node = smart_wheelchair_fusion.fog_lidar_node:main",
            "radar_node = smart_wheelchair_fusion.radar_node:main",
            "fusion_node = smart_wheelchair_fusion.fusion_node:main",
            "pedestrian_node = smart_wheelchair_fusion.pedestrian_node:main",
            "evaluation_node = smart_wheelchair_fusion.evaluation_node:main",
            "speed_governor_node = smart_wheelchair_fusion.speed_governor_node:main",
        ],
    },
)
