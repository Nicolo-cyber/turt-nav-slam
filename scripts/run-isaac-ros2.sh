# Runs Isaac Sim with its built-in ROS2 support

# TODO set this variable
export ISAAC_PATH=/home/cristian/isaacsim

if ! [[ -d $ISAAC_PATH ]]
then
    echo "Error: $ISAAC_PATH does not exist!"
    echo "Please edit this script with the correct path."
    exit 1
fi

export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$ISAAC_PATH/exts/omni.isaac.ros2_bridge/humble/lib

$ISAAC_PATH/isaac-sim.sh &


echo "iniciando contenedor ros2..."
docker run -it --rm \
    --name turt_ros2 \
    --net=host \
    --gpus all \
    -v /home/cristian/turt-slam-nav:/workspace/turt-slam-nav \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -e DISPLAY=$DISPLAY \
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    -e ROS_DOMAIN_ID=0 \
    turt-slam-nav-image /bin/bash
