import os
import shutil
import random

dataset_path = "Dataset"   # original dataset folder
output_path = "data"       # new folder

train_ratio = 0.8

for genre in os.listdir(dataset_path):
    genre_path = os.path.join(dataset_path, genre)

    if not os.path.isdir(genre_path):
        continue

    images = os.listdir(genre_path)
    random.shuffle(images)

    split_point = int(len(images) * train_ratio)

    train_images = images[:split_point]
    val_images = images[split_point:]

    for img in train_images:
        src = os.path.join(genre_path, img)
        dst = os.path.join(output_path, "train", genre)
        os.makedirs(dst, exist_ok=True)
        shutil.copy(src, dst)

    for img in val_images:
        src = os.path.join(genre_path, img)
        dst = os.path.join(output_path, "val", genre)
        os.makedirs(dst, exist_ok=True)
        shutil.copy(src, dst)

print("Dataset Split Completed ✅")