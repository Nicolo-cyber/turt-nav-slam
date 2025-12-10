#!/bin/bash

# Lanzar SLAM Toolbox en Isaac Sim
source /opt/ros/humble/setup.bash

ros2 launch slam_toolbox online_async_launch.py use_sim_time:=True

