
#!/bin/bash
# Uso:
#   ./record_nav2_episode.sh nombre_run
# Ejemplo:
#   ./record_nav2_episode.sh scene1_run01

set -eo pipefail

RUN_NAME=${1:-run_default}

# --- Entorno ROS 2 ---
source /opt/ros/humble/setup.bash

# --- Carpeta de salida ---
OUTPUT_DIR=/workspace/turt-slam-nav/bags
mkdir -p "${OUTPUT_DIR}"

echo "==============================================="
echo " Grabando episodio: ${RUN_NAME}"
echo " Carpeta: ${OUTPUT_DIR}/${RUN_NAME}"
echo " Cortar con CTRL+C para terminar."
echo "==============================================="

# --- Utilidad: añade tópico si existe ---
add_if_exists() {
  local topic="$1"
  if ros2 topic list | grep -E "^${topic}$" >/dev/null 2>&1; then
    TOPICS+=("${topic}")
  else
    echo "  (No encontrado) ${topic}"
  fi
}

# --- Lista de tópicos objetivo (ajusta según tu setup) ---
TOPICS=()

# Sensores visuales (no veo camera_info en tu lista; déjalo comentado si no existe)
add_if_exists "/rgb"
# add_if_exists "/rgb/camera_info"
# Si usas segunda cámara:
# add_if_exists "/rgb1"
# add_if_exists "/rgb1/camera_info"

# LiDAR
add_if_exists "/scan"

# Estado y control
add_if_exists "/cmd_vel"
add_if_exists "/cmd_vel_nav"       # si quieres distinguir el origen Nav2
add_if_exists "/cmd_vel_teleop"    # para runs de teleop (si aplican)
add_if_exists "/odom"
add_if_exists "/pose"              # si tu bridge publica pose (opcional)
add_if_exists "/speed_limit"       # Nav2 smoother (opcional)
add_if_exists "/evaluation"        # si guardas métricas (opcional)

# TF y reloj
add_if_exists "/tf"
add_if_exists "/tf_static"
add_if_exists "/clock"             # si Isaac Sim publica clock (no aparece en tu lista)

# Mapa
add_if_exists "/map"
add_if_exists "/map_metadata"
add_if_exists "/map_updates"

# Nav2: metas y planes
add_if_exists "/goal_pose"
add_if_exists "/plan"
add_if_exists "/local_plan"
add_if_exists "/received_global_plan"
add_if_exists "/transformed_global_plan"
add_if_exists "/plan_smoothed"     # si usas smoother

# Costmaps (muy útiles para análisis)
add_if_exists "/global_costmap/costmap"
add_if_exists "/global_costmap/costmap_raw"
add_if_exists "/global_costmap/costmap_updates"
add_if_exists "/global_costmap/footprint"
add_if_exists "/global_costmap/published_footprint"
add_if_exists "/local_costmap/costmap"
add_if_exists "/local_costmap/costmap_raw"
add_if_exists "/local_costmap/costmap_updates"
add_if_exists "/local_costmap/footprint"
add_if_exists "/local_costmap/published_footprint"
add_if_exists "/local_costmap/voxel_grid"

echo "Tópicos que se grabarán:"
for t in "${TOPICS[@]}"; do echo "  - $t"; done

# --- Opciones de compresión (ajusta a tu gusto) ---
# sin compresión: más rápido, más grande
COMPRESS_ARG=()
# Para comprimir con ZSTD (Humble lo soporta):
# COMPRESS_ARG=(--compression-mode file --compression-format zstd)

# --- Grabar rosbag ---
ros2 bag record "${TOPICS[@]}" -o "${OUTPUT_DIR}/${RUN_NAME}" "${COMPRESS_ARG[@]}"

