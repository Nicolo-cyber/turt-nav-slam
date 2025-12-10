#!/bin/bash

# Nombre del contenedor (cámbialo si el tuyo es diferente)
CONTAINER_NAME=turt_ros2

echo ">>> Iniciando sesión dentro del contenedor $CONTAINER_NAME ..."

docker exec -it $CONTAINER_NAME bash -c "\
    echo '>>> Cargando entorno ROS2 Humble...'; \
    source /opt/ros/humble/setup.bash; \

    echo '>>> Moviéndose al workspace turt-slam-nav/scripts ...'; \
    cd /workspace/turt-slam-nav/scripts || { echo 'No se encontró el directorio'; bash; exit; }; \

    echo '>>> Contenido del directorio scripts:'; \
    ls -la; \

    echo '>>> Entorno listo. Ahora podés ejecutar tus scripts ROS2 o SLAM.'; \
    bash"

