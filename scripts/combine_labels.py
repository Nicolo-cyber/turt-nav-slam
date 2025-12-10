import os
import pandas as pd

root_dir = "/workspace/turt-slam-nav/cil_dataset"
all_data = []

for folder in os.listdir(root_dir):
    folder_path = os.path.join(root_dir, folder)
    csv_path = os.path.join(folder_path, "labels.csv")
    if os.path.isfile(csv_path):
        df = pd.read_csv(csv_path)
        # Agrupar pares de imágenes (por número base)
        paired = {}
        for _, row in df.iterrows():
            name = row['image']
            base = name.split('_')[0]
            if base not in paired:
                paired[base] = {}
            if name.endswith('_0.jpg'):
                paired[base]['img0'] = name
            elif name.endswith('_1.jpg'):
                paired[base]['img1'] = name
            paired[base]['linear_x'] = row['linear_x']
            paired[base]['angular_z'] = row['angular_z']
            paired[base]['command'] = row['command']

        for base, entry in paired.items():
            if 'img0' in entry and 'img1' in entry:
                all_data.append({
                    'folder': folder,
                    'image_0': entry['img0'],
                    'image_1': entry['img1'],
                    'linear_x': entry['linear_x'],
                    'angular_z': entry['angular_z'],
                    'command': entry['command']
                })

combined_df = pd.DataFrame(all_data)
combined_df.to_csv(os.path.join(root_dir, "all_labels.csv"), index=False)

print("✅ all_labels.csv generado correctamente con pares de imágenes.")

