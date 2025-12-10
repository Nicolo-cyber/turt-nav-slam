import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import pandas as pd
import random
import numpy as np

# --- Reproducibilidad ---
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# --- Dataset personalizado ---
class CILDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.labels_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.command_map = {'STRAIGHT': 0, 'LEFT': 1, 'RIGHT': 2}

    def __len__(self):
        return len(self.labels_frame)

    def __getitem__(self, idx):
        folder = self.labels_frame.iloc[idx, 0]
        img_name_0 = self.labels_frame.iloc[idx, 1]
        img_name_1 = self.labels_frame.iloc[idx, 2]

        img_path_0 = os.path.join(self.root_dir, folder, 'images', img_name_0)
        img_path_1 = os.path.join(self.root_dir, folder, 'images', img_name_1)

        img0 = Image.open(img_path_0).convert('RGB')
        img1 = Image.open(img_path_1).convert('RGB')

        if self.transform:
            img0 = self.transform(img0)
            img1 = self.transform(img1)

        image = torch.cat([img0, img1], dim=2)  # Concatenar horizontalmente (3, H, W*2)

        linear_x = torch.tensor(self.labels_frame.iloc[idx, 3], dtype=torch.float32)
        angular_z = torch.tensor(self.labels_frame.iloc[idx, 4], dtype=torch.float32)
        command = torch.tensor(self.command_map[self.labels_frame.iloc[idx, 5]], dtype=torch.long)

        return image, linear_x, angular_z, command

# --- Transformaciones ---
transform = transforms.Compose([
    transforms.Resize((88, 200)),  # como en el paper
    transforms.ToTensor(),
])

# --- Cargar dataset ---
csv_path = '/workspace/turt-slam-nav/cil_dataset/all_labels.csv'
root_dir = '/workspace/turt-slam-nav/cil_dataset'
dataset = CILDataset(csv_path, root_dir, transform=transform)

# --- Split (80% train / 20% test) ---
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

# --- Red neuronal estilo CIL paper ---
class CILPaperModel(nn.Module):
    def __init__(self):
        super(CILPaperModel, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(48, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3),
            nn.ReLU()
        )

        self.flatten = nn.Flatten()

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Linear(64 * 1 * 38, 100),  # Ajustado para 200*2 = 400px ancho
                nn.ReLU(),
                nn.Linear(100, 50),
                nn.ReLU(),
                nn.Linear(50, 2)
            ) for _ in range(3)  # 3 comandos
        ])

    def forward(self, x, command):
        x = self.conv_layers(x)
        x = self.flatten(x)
        out = torch.zeros((x.size(0), 2), device=x.device)
        for i in range(x.size(0)):
            out[i] = self.branches[command[i]](x[i])
        return out

# --- Entrenamiento ---
model = CILPaperModel()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

print(f"Usando dispositivo: {device}")

optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()

best_loss = float('inf')
early_stop_count = 0

for epoch in range(30):
    model.train()
    total_loss = 0
    for images, lin_x, ang_z, commands in train_loader:
        images, lin_x, ang_z, commands = images.to(device), lin_x.to(device), ang_z.to(device), commands.to(device)
        target = torch.stack([lin_x, ang_z], dim=1)
        optimizer.zero_grad()
        pred = model(images, commands)
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"[Epoch {epoch+1}] Loss: {total_loss:.4f}")

    # Early Stopping básico
    if total_loss < best_loss:
        best_loss = total_loss
        early_stop_count = 0
        torch.save(model.state_dict(), '/workspace/turt-slam-nav/scripts/cil_paper_model.pth')
        print("\n✅ Modelo mejorado guardado.")
    else:
        early_stop_count += 1
        if early_stop_count >= 5:
            print("\n⏹️ Early stopping activado.")
            break

