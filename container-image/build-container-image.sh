#!/bin/bash
# build-container-image.sh

# Detener la ejecución si hay algún error
set -e

# Ir al directorio donde está el script
cd "$(dirname "$0")"

# Mostrar mensaje informativo
echo "🚀 Construyendo imagen Docker: turt-slam-nav-image:latest"
echo "📁 Contexto de build: $(pwd)"

# Ejecutar el build
docker build --no-cache -t turt-slam-nav-image:latest .

echo "✅ Imagen construida correctamente: turt-slam-nav-image:latest"

