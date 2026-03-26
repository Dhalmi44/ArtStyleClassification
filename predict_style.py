import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pickle

print("Art Style Prediction Started")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load style classes
with open("model/classes.pkl", "rb") as f:
    class_names = pickle.load(f)

print("Loaded styles:", class_names)

num_classes = len(class_names)

model = models.resnet18()

model.fc = nn.Linear(model.fc.in_features, num_classes)

model.load_state_dict(torch.load("model/art_model.pth", map_location=device))

model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

image_path = input("Enter image path: ")

image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

with torch.no_grad():

    outputs = model(image)

    probs = torch.softmax(outputs, dim=1)

    top_probs, top_classes = torch.topk(probs, 3)

print("\nTop 3 Styles\n")

for i in range(3):

    style = class_names[top_classes[0][i].item()]
    confidence = top_probs[0][i].item() * 100

    print(f"{i+1}. {style} — {confidence:.2f}%")
