import cv2
import easyocr
import numpy as np
import os

# -------- SETTINGS --------
dataset_path = r"C:\art\signature_dataset"
reference_path = r"C:\art\signature_dataset"
# Initialize OCR
reader = easyocr.Reader(['en'], gpu=False)

# ORB detector
orb = cv2.ORB_create()


# -------- FUNCTION: OCR DETECTION --------
def detect_text(image):
    h, w = image.shape[:2]
    
    # Focus bottom-right
    roi = image[int(h * 0.7):h, int(w * 0.6):w]
    
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # Enhance contrast
    enhanced = cv2.convertScaleAbs(gray, alpha=3.0, beta=30)
    
    _, thresh = cv2.threshold(enhanced, 100, 255, cv2.THRESH_BINARY_INV)
    
    results = reader.readtext(
        thresh,
        allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
    )
    
    texts = []
    for (_, text, prob) in results:
        if prob > 0.2 and len(text) >= 3:
            texts.append(text)
    
    return " ".join(texts).strip()


# -------- FUNCTION: ORB MATCHING --------
def match_signature(image):
    h, w = image.shape[:2]
    roi = image[int(h * 0.7):h, int(w * 0.6):w]
    
    gray1 = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    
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
        return best_match.replace(".jpg", "").replace(".png", "")
    else:
        return None


# -------- MAIN LOOP --------
print("\n==============================")
print("🎨 SIGNATURE DETECTION RESULTS")
print("==============================\n")

for file in os.listdir(dataset_path):
    if file.endswith((".jpg", ".png", ".jpeg")):
        
        image_path = os.path.join(dataset_path, file)
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Error loading {file}")
            continue
        
        print(f"\n📂 Processing: {file}")
        
        # Actual artist (from filename)
        actual_artist = file.split("_")[0]
        
        # -------- TRY OCR --------
        ocr_text = detect_text(image)
        
        if ocr_text:
            predicted = ocr_text
            method = "OCR"
        else:
            # -------- FALLBACK TO MATCHING --------
            match = match_signature(image)
            
            if match:
                predicted = match
                method = "ORB Matching"
            else:
                predicted = "Unknown"
                method = "Failed"
        
        # -------- OUTPUT --------
        print(f"🎯 Actual Artist   : {actual_artist}")
        print(f"🔍 Predicted       : {predicted}")
        print(f"⚙️ Method Used     : {method}")
