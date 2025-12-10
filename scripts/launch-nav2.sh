#!/bin/bash

#!/bin/bash
# Lanzar Nav2

source /opt/ros/humble/setup.bash

ros2 launch nav2_bringup navigation_launch.py use_sim_time:=True
# (aquí se pueden añadir parámetros: mapa, localization, etc., según su setup)

