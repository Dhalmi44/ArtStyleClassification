import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pickle

# ================= DEVICE =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= LOAD ARTIST CLASSES =================
with open("artist_classes.pkl", "rb") as f:
    class_names = pickle.load(f)

print("Loaded Artists:", class_names)

num_artists = len(class_names)

# ================= LOAD YEAR MAP =================
with open("artist_birth_map.pkl", "rb") as f:
    birth_map = pickle.load(f)


# ================= MODEL (MATCH TRAINING) =================
class MultiTaskModel(nn.Module):

    def __init__(self, num_artists, num_decades=26):
        super().__init__()

        self.base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        in_features = self.base.fc.in_features
        self.base.fc = nn.Identity()

        self.artist_head = nn.Linear(in_features, num_artists)
        self.decade_head = nn.Linear(in_features, num_decades)

    def forward(self, x):

        features = self.base(x)

        artist_out = self.artist_head(features)
        decade_out = self.decade_head(features)

        return artist_out, decade_out


# ================= LOAD MODEL =================
model = MultiTaskModel(num_artists).to(device)

state_dict = torch.load("best_model.pth", map_location=device)

model.load_state_dict(state_dict, strict=False)

model.eval()

print("Model Loaded Successfully")

# ================= IMAGE TRANSFORM =================
# MUST MATCH TRAINING
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# ================= PREDICTION FUNCTION =================
def predict_artist_year(image_path):

    image = Image.open(image_path).convert("RGB")

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        artist_out, _ = model(image)

        probs = torch.softmax(artist_out, dim=1)

    # ================= TOP 1 =================
    conf, pred = torch.max(probs, 1)

    artist = class_names[pred.item()]
    artist_conf = round(conf.item() * 100, 2)

    # ================= TOP 3 =================
    top3_prob, top3_idx = torch.topk(probs, 3)

    top3_artists = []

    for i in range(3):

        name = class_names[top3_idx[0][i].item()]
        confidence = round(top3_prob[0][i].item() * 100, 2)

        top3_artists.append((name, confidence))

    print("Top3 Predictions:", top3_artists)

    # ================= YEAR ESTIMATION =================
    if artist in birth_map:

        year = birth_map[artist]
        year_conf = artist_conf

    else:

        year = "Unknown"
        year_conf = 0

    return artist, year, artist_conf, year_conf, top3_artists
