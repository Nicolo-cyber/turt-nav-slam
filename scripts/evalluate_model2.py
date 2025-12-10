import os
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import DataLoader
from PIL import Image
import pandas as pd
from sklearn.metrics import mean_squared_error, classification_report
from cil_train_model2 import CILPaperModel

# Dataset para dos imágenes concatenadas
data_root = '/workspace/turt-slam-nav/cil_dataset'
class CILDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.labels_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.command_map = {'STRAIGHT': 0, 'LEFT': 1, 'RIGHT': 2}

    def __len__(self):
        return len(self.labels_frame)

    def __getitem__(self, idx):
        folder = self.labels_frame.iloc[idx, 0]
        img0_name = self.labels_frame.iloc[idx, 1]
        img1_name = self.labels_frame.iloc[idx, 2]

        img0_path = os.path.join(self.root_dir, folder, 'images', img0_name)
        img1_path = os.path.join(self.root_dir, folder, 'images', img1_name)

        img0 = Image.open(img0_path).convert('RGB')
        img1 = Image.open(img1_path).convert('RGB')

        if self.transform:
            img0 = self.transform(img0)
            img1 = self.transform(img1)

        image = torch.cat((img0, img1), dim=2)  # concat horizontal (W)
        linear_x = torch.tensor(self.labels_frame.iloc[idx, 3], dtype=torch.float32)
        angular_z = torch.tensor(self.labels_frame.iloc[idx, 4], dtype=torch.float32)
        command = torch.tensor(self.command_map[self.labels_frame.iloc[idx, 5]], dtype=torch.long)

        return image, linear_x, angular_z, command

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Dataset de evaluación
csv_path = os.path.join(data_root, 'test_labels.csv')
root_dir = data_root

test_dataset = CILDataset(csv_path, root_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Modelo
model = CILPaperModel()
model.load_state_dict(torch.load('/workspace/turt-slam-nav/scripts/cil_model.pth'))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()

# Evaluación
mse_linear = []
mse_angular = []
pred_commands = []
true_commands = []

with torch.no_grad():
    for images, lin_x, ang_z, commands in test_loader:
        images = images.to(device)
        lin_x = lin_x.to(device)
        ang_z = ang_z.to(device)
        commands = commands.to(device)

        targets = torch.stack([lin_x, ang_z], dim=1)
        outputs = model(images, commands)

        mse_linear.extend((outputs[:, 0] - targets[:, 0]).cpu().numpy())
        mse_angular.extend((outputs[:, 1] - targets[:, 1]).cpu().numpy())
        pred_commands.extend(commands.cpu().numpy())
        true_commands.extend(commands.cpu().numpy())

print("\n📊 Evaluación del modelo ResNet (2 cámaras):")
print("- MSE Linear X:", mean_squared_error([0]*len(mse_linear), mse_linear))
print("- MSE Angular Z:", mean_squared_error([0]*len(mse_angular), mse_angular))
print("- Comandos utilizados (condicionales):")
print(classification_report(true_commands, pred_commands, target_names=['STRAIGHT', 'LEFT', 'RIGHT']))
