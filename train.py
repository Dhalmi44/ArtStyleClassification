import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torch.utils.data import DataLoader, random_split
from PIL import ImageFile
import os
import glob

# ===============================
# FIX IMAGE ERRORS
# ===============================
ImageFile.LOAD_TRUNCATED_IMAGES = True


def main():

    # ===============================
    # PATH
    # ===============================
    dataset_path = r"C:\art\Dataset"

    # ===============================
    # TRANSFORMS
    # ===============================
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    # ===============================
    # LOAD DATASET
    # ===============================
    dataset = datasets.ImageFolder(dataset_path, transform=transform)

    print("Total Images:", len(dataset))
    print("Classes:", dataset.classes)

    # ===============================
    # SPLIT DATA
    # ===============================
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Windows-safe
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, num_workers=0)

    # ===============================
    # MODEL
    # ===============================
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)

    num_classes = len(dataset.classes)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )

    # ===============================
    # AUTO RESUME LOGIC
    # ===============================
    start_epoch = 0

    saved_models = glob.glob("model_epoch_*.pth")

    if saved_models:
        latest_model = sorted(saved_models, key=lambda x: int(x.split("_")[-1].split(".")[0]))[-1]

        model.load_state_dict(torch.load(latest_model))
        start_epoch = int(latest_model.split("_")[-1].split(".")[0])

        print(f"✅ Resuming from epoch {start_epoch}")

    # ===============================
    # DEVICE
    # ===============================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # ===============================
    # LOSS & OPTIMIZER
    # ===============================
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    # ===============================
    # TOTAL EPOCHS
    # ===============================
    total_epochs = 10

    # ===============================
    # TRAINING LOOP
    # ===============================
    for epoch in range(start_epoch, total_epochs):

        print(f"\n🚀 Epoch [{epoch+1}/{total_epochs}] STARTED")

        # ---- TRAIN ----
        model.train()
        running_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_acc = 100 * correct / total

        # ---- VALIDATION ----
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                _, predicted = torch.max(outputs, 1)

                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = 100 * val_correct / val_total

        print(f"Loss: {running_loss/len(train_loader):.4f}")
        print(f"Train Accuracy: {train_acc:.2f}%")
        print(f"Validation Accuracy: {val_acc:.2f}%")

        # ===============================
        # SAVE MODEL
        # ===============================
        torch.save(model.state_dict(), f"model_epoch_{epoch+1}.pth")

        print(f"✅ Saved model_epoch_{epoch+1}.pth")

    print("\n🎉 TRAINING COMPLETED")


# ===============================
# WINDOWS FIX
# ===============================
if __name__ == "__main__":
    main()
