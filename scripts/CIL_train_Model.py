import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ----------------- SEMILLA PARA REPRODUCIBILIDAD -----------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ----------------- DATASET -----------------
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

        image = torch.cat((img0, img1), dim=2)

        linear_x = torch.tensor(row['linear_x'], dtype=torch.float32)
        angular_z = torch.tensor(row['angular_z'], dtype=torch.float32)
        command = torch.tensor(self.command_map[row['command']], dtype=torch.long)

        return image, linear_x, angular_z, command

# ----------------- TRANSFORMACIONES -----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ----------------- MODELO -----------------
class CILModel(nn.Module):
    def __init__(self):
        super(CILModel, self).__init__()
        weights = models.ResNet18_Weights.DEFAULT
        self.feature_extractor = models.resnet18(weights=weights)
        self.feature_extractor.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.feature_extractor.fc = nn.Identity()

        self.branch_straight = nn.Linear(512, 2)
        self.branch_left = nn.Linear(512, 2)
        self.branch_right = nn.Linear(512, 2)

    def forward(self, x, command):
        features = self.feature_extractor(x)
        outputs = torch.zeros((x.size(0), 2), device=x.device)
        for i in range(x.size(0)):
            if command[i] == 0:
                outputs[i] = self.branch_straight(features[i])
            elif command[i] == 1:
                outputs[i] = self.branch_left(features[i])
            elif command[i] == 2:
                outputs[i] = self.branch_right(features[i])
        return outputs

if __name__ == "__main__":
    # ----------------- CARGA DATASET Y SPLIT -----------------
    csv_path = '/workspace/turt-slam-nav/cil_dataset/all_labels.csv'
    root_dir = '/workspace/turt-slam-nav/cil_dataset'
    full_df = pd.read_csv(csv_path)
    train_val_df, test_df = train_test_split(full_df, test_size=0.1, random_state=SEED)
    train_df, val_df = train_test_split(train_val_df, test_size=0.1, random_state=SEED)

    train_df.to_csv('/workspace/turt-slam-nav/cil_dataset/train_labels.csv', index=False)
    val_df.to_csv('/workspace/turt-slam-nav/cil_dataset/val_labels.csv', index=False)
    test_df.to_csv('/workspace/turt-slam-nav/cil_dataset/test_labels.csv', index=False)

    train_dataset = CILDataset('/workspace/turt-slam-nav/cil_dataset/train_labels.csv', root_dir, transform=transform)
    val_dataset = CILDataset('/workspace/turt-slam-nav/cil_dataset/val_labels.csv', root_dir, transform=transform)
    test_dataset = CILDataset('/workspace/turt-slam-nav/cil_dataset/test_labels.csv', root_dir, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # ----------------- ENTRENAMIENTO -----------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CILModel().to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    best_loss = float('inf')
    patience = 5
    counter = 0

    for epoch in range(50):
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

        val_loss = 0
        model.eval()
        with torch.no_grad():
            for images, lin_x, ang_z, commands in val_loader:
                images, lin_x, ang_z, commands = images.to(device), lin_x.to(device), ang_z.to(device), commands.to(device)
                target = torch.stack([lin_x, ang_z], dim=1)
                pred = model(images, commands)
                loss = criterion(pred, target)
                val_loss += loss.item()

        print(f"[Epoch {epoch+1}] Train Loss: {total_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            counter = 0
            torch.save(model.state_dict(), '/workspace/turt-slam-nav/scripts/cil_model.pth')
            print("✅ Nuevo mejor modelo guardado.")
        else:
            counter += 1
            if counter >= patience:
                print("⛔ Early stopping activado.")
                break

    # ----------------- EVALUACIÓN FINAL -----------------
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, lin_x, ang_z, commands in test_loader:
            images, lin_x, ang_z, commands = images.to(device), lin_x.to(device), ang_z.to(device), commands.to(device)
            target = torch.stack([lin_x, ang_z], dim=1)
            pred = model(images, commands)

            y_true.extend(target.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())

    true_arr = np.array(y_true)
    pred_arr = np.array(y_pred)

    mse = mean_squared_error(true_arr, pred_arr)
    rmse = np.sqrt(mse)
    r2 = r2_score(true_arr, pred_arr)

    print("\n📊 Evaluación en conjunto de test:")
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R² Score:", r2)

    # ----------------- VISUALIZACIÓN FEATURES -----------------
    def visualize_features(model, image_tensor):
        model.eval()
        with torch.no_grad():
            image_tensor = image_tensor.to(device)
            image_tensor = image_tensor.unsqueeze(0)
            features = model.feature_extractor(image_tensor)
            features = features.squeeze().cpu().numpy()

        plt.figure(figsize=(12, 4))
        plt.plot(features)
        plt.title("Activaciones de los features visuales extraídos")
        plt.xlabel("Índice del feature")
        plt.ylabel("Valor")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("/workspace/turt-slam-nav/scripts/features_plot.png")
        print("🧠 Features visuales guardados en 'features_plot.png'")

    # Visualización rápida
    demo_img, _, _, _ = test_dataset[0]
    visualize_features(model, demo_img)

