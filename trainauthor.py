import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import datasets, models
from torch.utils.data import DataLoader, random_split
import pandas as pd
import re

# ================= SETTINGS =================
DATA_DIR = r"C:\art\artistdataset\images\images"  # <-- CHANGE if needed
CSV_PATH = r"C:\art\artistdataset\artists.csv"

BATCH_SIZE = 16
EPOCHS = 18
LR = 0.0001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ================= TRANSFORMS =================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])
# ================= LOAD DATASET =================
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

print("\n✅ ARTISTS DETECTED:")
print(dataset.classes)
print("Total Artists:", len(dataset.classes))

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

num_artists = len(dataset.classes)

# ================= LOAD CSV =================
df = pd.read_csv(CSV_PATH, encoding="latin1")

decade_map = {}
decades = set()

for _, row in df.iterrows():

    # Clean artist name
    name = str(row["name"]).strip()
    name = name.replace(" ", "_")
    name = name.encode("ascii", "ignore").decode()

    # Extract first 4-digit year
    years_str = str(row["years"])
    match = re.search(r"\d{4}", years_str)

    if match:
        birth_year = int(match.group())
        decade = (birth_year // 10) * 10

        decade_map[name] = decade
        decades.add(decade)

# Create decade index mapping
decade_list = sorted(list(decades))
decade_to_idx = {d: i for i, d in enumerate(decade_list)}
num_decades = len(decade_list)

print("Number of decades:", num_decades)


# ================= MODEL =================
class MultiTaskModel(nn.Module):

    def __init__(self, num_artists, num_decades):
        super().__init__()
        self.base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        in_features = self.base.fc.in_features
        self.base.fc = nn.Identity()

        self.artist_head = nn.Linear(in_features, num_artists)
        self.decade_head = nn.Linear(in_features, num_decades)

    def forward(self, x):
        features = self.base(x)
        return self.artist_head(features), self.decade_head(features)


model = MultiTaskModel(num_artists, num_decades).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_val_acc = 0

# ================= TRAINING =================
for epoch in range(EPOCHS):

    model.train()
    train_correct = 0
    total = 0
    train_loss = 0

    for images, labels in train_loader:

        images, labels = images.to(device), labels.to(device)

        artist_names = [dataset.classes[label] for label in labels.cpu().numpy()]

        decade_labels = []
        for name in artist_names:
            if name in decade_map:
                decade_labels.append(decade_to_idx[decade_map[name]])
            else:
                decade_labels.append(0)  # fallback safety

        decade_labels = torch.tensor(decade_labels).to(device)

        optimizer.zero_grad()

        artist_out, decade_out = model(images)

        loss_artist = criterion(artist_out, labels)
        loss_decade = criterion(decade_out, decade_labels)

        loss = loss_artist + loss_decade

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = torch.max(artist_out, 1)
        train_correct += (predicted == labels).sum().item()
        total += labels.size(0)

    train_acc = 100 * train_correct / total

    # ================= VALIDATION =================
    model.eval()
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:

            images, labels = images.to(device), labels.to(device)
            artist_out, _ = model(images)

            _, predicted = torch.max(artist_out, 1)

            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)

    val_acc = 100 * val_correct / val_total

    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_acc:.2f}%")
    print(f"Validation Accuracy: {val_acc:.2f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_model.pth")
        print("🔥 Best model saved!")

print("\nTraining Complete")
print("Best Validation Accuracy:", best_val_acc)

import pickle

with open("artist_classes.pkl", "wb") as f:
    pickle.dump(dataset.classes, f)

print("Artist Classes Saved Successfully!")
