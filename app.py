# =====================================================
# ART INTELLIGENCE SYSTEM - FINAL INTEGRATED APP
# =====================================================

from flask import Flask, render_template, request, redirect, url_for, session
from predict_author_year import predict_artist_year
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from PIL import Image
import os
import json
import random
import sqlite3
import matplotlib
from flask import send_from_directory
matplotlib.use('Agg')
import pytesseract
import cv2
import matplotlib.pyplot as plt
import io
import base64
# ---------------- FLASK ----------------
app = Flask(__name__)
app.secret_key = "artproject_secret"
# =====================================================
# DATABASE SETUP
# =====================================================


@app.route("/dataset/<path:filename>")
def dataset(filename):
    return send_from_directory("C:/art", filename)


def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS scores(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        score INTEGER,
        total INTEGER
    )
    """)

    conn.commit()
    conn.close()


init_db()

# =====================================================
# LOAD AI MODEL (MATCH TRAINING)
# =====================================================
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from torchvision.models import efficientnet_b0

dataset_path = r"C:\art\Dataset"

train_dataset = datasets.ImageFolder(dataset_path)
class_names = train_dataset.classes
num_classes = len(class_names)

model = efficientnet_b0(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model.load_state_dict(torch.load("model\model_epoch_5.pth", map_location=device))
state_dict = torch.load("model/model_epoch_5.pth", map_location=device)
model.load_state_dict(state_dict)

model.to(device)
model.eval()

# 🔥 NORMALIZED TRANSFORM (IMPORTANT)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# =====================================================
# STYLE PREDICTION FUNCTION
# =====================================================


def predict_style(image_path):

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs[0], dim=0)

    probs = probs.cpu().numpy()
    top3_idx = probs.argsort()[-3:][::-1]

    results = []
    for idx in top3_idx:
        results.append({
            "label": class_names[idx],
            "confidence": round(float(probs[idx] * 100), 2)
        })

    # PIE CHART
    labels = [r["label"] for r in results]
    values = [r["confidence"] for r in results]

    fig, ax = plt.subplots()
    ax.pie(values, labels=labels, autopct='%1.1f%%')
    ax.set_title("Top-3 Style Distribution")

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    chart = base64.b64encode(buf.getvalue()).decode('utf8')
    plt.close(fig)

    return results, chart

# =====================================================
# ROUTES
# =====================================================


@app.route("/")
def home():
    return render_template("index.html")


# STYLE CLASSIFICATION
@app.route("/classification", methods=["GET", "POST"])
def classification():

    if request.method == "POST":

        file = request.files["image"]

        upload_folder = "static/uploads"
        os.makedirs(upload_folder, exist_ok=True)

        path = os.path.join(upload_folder, file.filename)
        file.save(path)

        predictions, chart = predict_style(path)

        return render_template(
            "style.html",
            image_path=path,
            predictions=predictions,
            chart=chart
        )

    return render_template("style.html")

# =====================================================
# LOGIN SYSTEM
# =====================================================

# =====================================================
# QUIZ SYSTEM
# =====================================================


@app.route("/quiz")
def quiz_home():
    return render_template("quiz_home.html")


@app.route("/start_quiz", methods=["POST"])
def start_quiz():

    topic = request.form["topic"]
    level = request.form["level"]

    with open("quiz_data/questions.json") as f:
        data = json.load(f)

    questions = data[topic][level]
    random.shuffle(questions)
    questions = questions[:10]

    session["questions"] = questions
    session["index"] = 0
    session["score"] = 0

    return redirect(url_for("quiz_play"))


@app.route("/quiz_play", methods=["GET", "POST"])
def quiz_play():

    questions = session["questions"]

    if request.method == "POST":

        ans = request.form.get("answer")
        i = session["index"]

        if ans == questions[i]["answer"]:
            session["score"] += 1

        session["index"] += 1

    i = session["index"]

    if i >= len(questions):
        return redirect(url_for("quiz_result"))

    return render_template(
        "quiz_play.html",
        question=questions[i],
        qno=i + 1,
        total=len(questions)
    )


@app.route("/quiz_result")
def quiz_result():

    score = session["score"]
    total = len(session["questions"])

    if "user" in session:
        conn = sqlite3.connect("database.db")
        c = conn.cursor()
        c.execute(
            "INSERT INTO scores(username,score,total) VALUES(?,?,?)",
            (session["user"], score, total)
        )
        conn.commit()
        conn.close()

    return render_template(
        "quiz_result.html",
        score=score,
        total=total
    )

# =====================================================
# LEADERBOARD
# =====================================================


@app.route("/leaderboard")
def leaderboard():

    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute("""
    SELECT username, MAX(score)
    FROM scores
    GROUP BY username
    ORDER BY MAX(score) DESC
    """)

    data = c.fetchall()
    conn.close()

    return render_template("leaderboard.html", data=data)


from predict_author_year import predict_artist_year

# ================= HOME PAGE =================


# ================= AUTHOR YEAR PAGE =================
@app.route('/author_year')
def author_year():
    return render_template("author_year.html")


# ================= PREDICTION =================
@app.route('/predict_author_year', methods=['POST'])
def predict_author_year():

    file = request.files['file']

    upload_folder = os.path.join("static", "uploads")
    os.makedirs(upload_folder, exist_ok=True)

    filename = file.filename
    filepath = os.path.join(upload_folder, filename)

    file.save(filepath)

    # AI prediction
    artist, year, artist_conf, year_conf, top3_artists = predict_artist_year(filepath)

    image_url = url_for('static', filename='uploads/' + filename)

    return render_template(
        "author_year.html",
        artist=artist,
        year=year,
        artist_conf=artist_conf,
        year_conf=year_conf,
        top3_artists=top3_artists,
        image=image_url
    )


UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

import easyocr
reader = easyocr.Reader(['en'], gpu=False)


# ================= SIGNATURE DETECTION FUNCTION =================
def detect_signature(image_path):

    image = cv2.imread(image_path)
    if image is None:
        return "Error loading image"

    h, w = image.shape[:2]

    # -------- ROI (bottom-right) --------
    roi = image[int(h * 0.7):h, int(w * 0.6):w]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Contrast enhancement
    enhanced = cv2.convertScaleAbs(gray, alpha=3.0, beta=30)

    _, thresh = cv2.threshold(enhanced, 100, 255, cv2.THRESH_BINARY_INV)

    # -------- EASY OCR --------
    reader = easyocr.Reader(['en'], gpu=False)

    results = reader.readtext(
        thresh,
        allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
    )

    texts = []
    for (_, text, prob) in results:
        if prob > 0.2 and len(text) >= 3:
            texts.append(text)

    # -------- RETURN RESULT --------
    if texts:
        return " ".join(texts)

    # -------- BACKUP: ORB MATCHING --------
    orb = cv2.ORB_create()
    kp1, des1 = orb.detectAndCompute(gray, None)

    reference_path = r"C:\art\signature_dataset"

    best_match = None
    best_score = 0

    for file in os.listdir(reference_path):
        ref_path = os.path.join(reference_path, file)

        ref = cv2.imread(ref_path)
        if ref is None:
            continue

        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        kp2, des2 = orb.detectAndCompute(ref_gray, None)

        if des1 is None or des2 is None:
            continue

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)

        score = len(matches)

        if score > best_score:
            best_score = score
            best_match = file

    if best_match:
        return best_match.split(".")[0]

    return "Signature not detected"

# ================= SIGNATURE PAGE =================


@app.route("/signature", methods=["GET", "POST"])
def signature_page():

    image_path = None
    signature_text = None

    if request.method == "POST":

        file = request.files["image"]

        if file and file.filename != "":

            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            image_path = filepath

            signature_text = detect_signature(filepath)

    return render_template(
        "signature.html",
        image_path=image_path,
        signature_text=signature_text
    )

# ================= RUN SERVER =================


if __name__ == "__main__":
    app.run(debug=True)
