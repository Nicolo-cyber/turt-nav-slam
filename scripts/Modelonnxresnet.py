print("dispositivo")
import torch
print("dispositivo")
from CIL_train_Model import CILModel  # asegúrate de que esta ruta es correcta
print("dispositivo")
# Dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Modelo instanciar y cargar")
# 1. Instanciar y cargar modelo
model = CILModel().to(device)
model.load_state_dict(torch.load('/workspace/turt-slam-nav/scripts/cil_model.pth', map_location=device))
model.eval()
print("dummy")
# 2. Crear dummy input: (batch_size, 3 canales, alto, ancho) => (1, 3, 224, 448)
dummy_input = torch.randn(1, 3, 224, 448, device=device)

# 3. Comando de prueba (ej: 0 para STRAIGHT)
dummy_command = torch.tensor([0], device=device)

# 4. Exportar a ONNX
torch.onnx.export(
    model,
    (dummy_input, dummy_command),  # entrada como tu modelo espera
    "/workspace/turt-slam-nav/scripts/cil_model.onnx",  # ruta destino
    input_names=['image', 'command'],
    output_names=['output'],
    dynamic_axes={
        'image': {0: 'batch_size'},
        'command': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    },
    opset_version=11
)

print("✅ Modelo exportado como ONNX en 'scripts/cil_model.onnx'")

