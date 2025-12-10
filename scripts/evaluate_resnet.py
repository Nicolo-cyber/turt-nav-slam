import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, classification_report
from CIL_train_Model import CILModel

# ----------------- Dataset para imágenes concatenadas -----------------
class CILDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.labels_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.command_map = {'STRAIGHT': 0, 'LEFT': 1, 'RIGHT': 2}

    def __len__(self):
        return len(self.labels_frame)

    def __getitem__(self, idx):
        row = self.labels_frame.iloc[idx]
        img_path_0 = os.path.join(self.root_dir, row['folder'], 'images', row['image_0'])
        img_path_1 = os.path.join(self.root_dir, row['folder'], 'images', row['image_1'])

        img0 = Image.open(img_path_0).convert('RGB')
        img1 = Image.open(img_path_1).convert('RGB')

        if self.transform:
            img0 = self.transform(img0)
            img1 = self.transform(img1)

        image = torch.cat((img0, img1), dim=2)  # (3, 224, 448)

        linear_x = torch.tensor(row['linear_x'], dtype=torch.float32)
        angular_z = torch.tensor(row['angular_z'], dtype=torch.float32)
        command = torch.tensor(self.command_map[row['command']], dtype=torch.long)

        return image, linear_x, angular_z, command

# ----------------- Transformaciones -----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ----------------- Cargar modelo y dataset -----------------
root_dir = "/workspace/turt-slam-nav/cil_dataset"
csv_path = os.path.join(root_dir, "test_labels.csv")
test_dataset = CILDataset(csv_path, root_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

model = CILModel()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load("/workspace/turt-slam-nav/scripts/cil_model.pth", map_location=device))
model.to(device)
model.eval()

# ----------------- Evaluación -----------------
mse_linear, mse_angular = [], []
pred_commands, true_commands = [], []

with torch.no_grad():
    for images, lin_x, ang_z, commands in test_loader:
        images, lin_x, ang_z, commands = images.to(device), lin_x.to(device), ang_z.to(device), commands.to(device)

        targets = torch.stack([lin_x, ang_z], dim=1)
        outputs = model(images, commands)

        mse_linear.extend((outputs[:, 0] - targets[:, 0]).cpu().numpy())
        mse_angular.extend((outputs[:, 1] - targets[:, 1]).cpu().numpy())
        pred_commands.extend(commands.cpu().numpy())
        true_commands.extend(commands.cpu().numpy())

print("\n📊 Evaluación del modelo CIL (resnet con dos cámaras):")
print("- MSE Linear X:", mean_squared_error([0]*len(mse_linear), mse_linear))
print("- MSE Angular Z:", mean_squared_error([0]*len(mse_angular), mse_angular))
print("- Comandos utilizados (condicionales):")
print(classification_report(true_commands, pred_commands, target_names=['STRAIGHT', 'LEFT', 'RIGHT']))

# ----------------- Grad-CAM Visual -----------------
def visualize_features(model, image_tensor):
    model.eval()
    image_tensor = image_tensor.unsqueeze(0).to(device)
    image_tensor.requires_grad = True

    # Hook para capturar activaciones y gradientes
    activations = {}
    def forward_hook(module, input, output):
        activations['value'] = output

    handle = model.feature_extractor.layer4.register_forward_hook(forward_hook)
    output = model(image_tensor, torch.tensor([0]).to(device))
    loss = output[0][0]
    loss.backward()

    grads = image_tensor.grad.data
    fmap = activations['value'].squeeze().detach().cpu()
    weights = grads[0].mean(dim=(1, 2)).cpu()
    cam = torch.zeros(fmap.shape[1:])

    for i, w in enumerate(weights):
        cam += w * fmap[i]

    cam = cam.numpy()
    cam = np.maximum(cam, 0)
    cam = cam / np.max(cam)
    cam = np.uint8(255 * cam)
    cam = Image.fromarray(cam).resize((448, 224))

    img = image_tensor.squeeze().cpu()
    img = img.permute(1, 2, 0).numpy()
    img = (img * [0.229, 0.224, 0.225]) + [0.485, 0.456, 0.406]
    img = np.clip(img, 0, 1)
    img = np.uint8(255 * img)

    plt.imshow(img)
    plt.imshow(cam, cmap='jet', alpha=0.5)
    plt.title("Grad-CAM sobre imagen de entrada")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("/workspace/turt-slam-nav/scripts/gradcam.png")
    print("✅ Grad-CAM guardado como 'gradcam.png'")

# Visualización para muestra
sample_img, _, _, _ = test_dataset[0]
visualize_features(model, sample_img)


