FROM docker.io/osrf/ros:humble-desktop-full-jammy

# ============================================================================
# INSTALACIÓN DE PAQUETES ROS2 Y SISTEMA
# ============================================================================
RUN apt update && \
    apt install -y \
        # ROS2 Navigation
        ros-humble-teleop-twist-joy \
        ros-humble-navigation2 \
        ros-humble-nav2-bringup \
        ros-humble-slam-toolbox \
        ros-humble-rmw-cyclonedds-cpp \
        # ROS2 Computer Vision y mensajes
        ros-humble-cv-bridge \
        ros-humble-sensor-msgs \
        ros-humble-nav-msgs \
        ros-humble-geometry-msgs \
        # ROS2 Rosbag
        ros-humble-rosbag2-py \
        ros-humble-rosbag2-storage-default-plugins \
        # Herramientas de desarrollo
        python3-colcon-common-extensions \
        python3-pip \
        git \
        wget \
        curl && \
    rm -rf /var/lib/apt/lists/*

# ============================================================================
# INSTALAR PyTorch CON CUDA (para RTX 3090)
# ============================================================================
# Nota: Se instala ANTES de requirements.txt para evitar conflictos
RUN pip3 install --no-cache-dir \
    torch==2.1.0+cu121 \
    torchvision==0.16.0+cu121 \
    torchaudio==2.1.0+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

# ============================================================================
# COPIAR E INSTALAR DEPENDENCIAS PYTHON
# ============================================================================
# Copiar requirements.txt
COPY requirements.txt /tmp/requirements.txt

# Modificar requirements.txt para evitar reinstalar PyTorch
RUN sed -i '/^torch/d' /tmp/requirements.txt && \
    sed -i '/^torchvision/d' /tmp/requirements.txt && \
    sed -i '/^torchaudio/d' /tmp/requirements.txt

# Instalar todas las dependencias de requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

# Instalar dependencias adicionales específicas (si no están en requirements.txt)
RUN pip3 install --no-cache-dir \
    pandas \
    rosbags==0.9.0

# ============================================================================
# CONFIGURACIÓN DEL WORKSPACE
# ============================================================================
# Crear carpeta de trabajo
RUN mkdir -p /workspace/RedNeuronalCIL
WORKDIR /workspace/RedNeuronalCIL

# Copiar el código del proyecto (opcional, puedes montarlo como volumen)
# COPY . /workspace/RedNeuronalCIL/

# ============================================================================
# CONFIGURACIÓN DE ROS2
# ============================================================================
# Source ROS2 automáticamente en cada sesión
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
RUN echo "export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp" >> ~/.bashrc

# ============================================================================
# SCRIPT DE ENTRADA
# ============================================================================
COPY ./ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x /ros_entrypoint.sh
ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash"]
