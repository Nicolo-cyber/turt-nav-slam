#!/bin/bash
# =====================================================
# Run a command inside the ROS2 container
# =====================================================

IMAGE=turt-slam-nav-image:latest
DOCKER_IMAGE=docker.io/bcaian/turt-slam-nav-image:latest

# Verificar si existe la imagen remota
if docker image inspect "$DOCKER_IMAGE" > /dev/null 2>&1; then
    echo "Usando imagen del registro remoto"
    IMAGE=$DOCKER_IMAGE

fi

# Ejecutar el comando dentro del contenedor
docker run --rm -ti \
    --network host \
    --ipc host \
    -e HOME=/workspace \
    -e DISPLAY \
    --volume $PWD:/workspace:z \
    --volume /tmp/.X11-unix:/tmp/.X11-unix:z \
    --device /dev/dri \
    --device /dev/input \
    --security-opt=label=type:container_runtime_t \
    $IMAGE \
    "$@"
