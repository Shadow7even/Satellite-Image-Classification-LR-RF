import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
import joblib
import pandas as pd
import requests
import zipfile
import urllib3
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, ConfusionMatrixDisplay
from skimage.feature import hog

# ── 1. DOWNLOAD DATA (Bypassing SSL as in your original notebook) ──
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
url = "https://madm.dfki.de/files/sentinel/EuroSAT.zip"
zip_path = "EuroSAT.zip"
data_dir = os.path.join("data", "EuroSAT")

if not os.path.exists(data_dir):
    print("Downloading EuroSAT dataset...")
    r = requests.get(url, stream=True, verify=False)
    with open(zip_path, 'wb') as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    print("Extracting images...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("data")
    os.rename("data/2750", data_dir) # standardizing folder name
print(f"Dataset ready in: {data_dir}")

# ── 2. LOAD DATA ──
def load_eurosat_data(base_path):
    images, labels = [], []
    class_names = sorted([d for d in os.listdir(base_path) if not d.startswith('.')])
    for idx, class_name in enumerate(class_names):
        class_path = os.path.join(base_path, class_name)
        for img_name in os.listdir(class_path):
            img = cv2.imread(os.path.join(class_path, img_name))
            if img is None: continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype('float32') / 255.0
            images.append(img)
            labels.append(idx)
    return np.array(images), np.array(labels), class_names

X_raw, y, class_names = load_eurosat_data(data_dir)

# ── 3. SPLIT DATA ──
X_flattened = X_raw.reshape(X_raw.shape[0], -1)
X_train, X_temp, y_train, y_temp = train_test_split(X_flattened, y, test_size=0.30, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

# ── 4. LOAD MODELS (CHANGED: Using local relative path instead of Drive) ──
models_dir = 'models'
try:
    lr_flat    = joblib.load(os.path.join(models_dir, 'LR_flat.pkl'))
    rf_flat    = joblib.load(os.path.join(models_dir, 'RF_flat.pkl'))
    lr_pca_100 = joblib.load(os.path.join(models_dir, 'LR_pca_100.pkl'))
    rf_pca_100 = joblib.load(os.path.join(models_dir, 'RF_pca_100.pkl'))
    lr_pca_200 = joblib.load(os.path.join(models_dir, 'LR_pca_200.pkl'))
    rf_pca_200 = joblib.load(os.path.join(models_dir, 'RF_pca_200.pkl'))
    lr_pca_500 = joblib.load(os.path.join(models_dir, 'LR_pca_500.pkl'))
    rf_pca_500 = joblib.load(os.path.join(models_dir, 'RF_pca_500.pkl'))
    lr_hog     = joblib.load(os.path.join(models_dir, 'LR_hog.pkl'))
    rf_hog     = joblib.load(os.path.join(models_dir, 'RF_hog.pkl'))
    pca_obj    = joblib.load(os.path.join(models_dir, 'pca_500.pkl')) # Loaded from training
except FileNotFoundError:
    print("ERROR: Models not found! Please run train_models.py first.")
    exit()

# ── 5. PREPARE VALIDATION FEATURES ──
X_val_flat = X_val
X_test_flat = X_test

# Use the loaded PCA object to ensure dimensionality matches
X_val_pca_500 = pca_obj.transform(X_val)
X_val_pca_100 = X_val_pca_500[:, :100]
X_val_pca_200 = X_val_pca_500[:, :200]

def extract_hog(X):
    hog_features = []
    for img in X.reshape(-1, 64, 64, 3):
        gray = cv2.cvtColor((img*255).astype('uint8'), cv2.COLOR_RGB2GRAY)
        features = hog(gray, pixels_per_cell=(8,8), cells_per_block=(2,2))
        hog_features.append(features)
    return np.array(hog_features)

X_val_hog = extract_hog(X_val)

# ── 6. EVALUATE & PLOT ──
def evaluate(model, X, y, model_name, feature_name):
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    macro_f1 = f1_score(y, y_pred, average='macro')
    cm = confusion_matrix(y, y_pred)
    return {"Model": model_name, "Features": feature_name, "Accuracy": acc, "Macro F1": macro_f1, "Confusion Matrix": cm}

results = [
    evaluate(lr_flat, X_val_flat, y_val, "LR", "Flat"),
    evaluate(rf_flat, X_val_flat, y_val, "RF", "Flat"),
    evaluate(lr_pca_100, X_val_pca_100, y_val, "LR", "PCA-100"),
    evaluate(rf_pca_100, X_val_pca_100, y_val, "RF", "PCA-100"),
    evaluate(lr_pca_200, X_val_pca_200, y_val, "LR", "PCA-200"),
    evaluate(rf_pca_200, X_val_pca_200, y_val, "RF", "PCA-200"),
    evaluate(lr_pca_500, X_val_pca_500, y_val, "LR", "PCA-500"),
    evaluate(rf_pca_500, X_val_pca_500, y_val, "RF", "PCA-500"),
    evaluate(lr_hog, X_val_hog, y_val, "LR", "HOG"),
    evaluate(rf_hog, X_val_hog, y_val, "RF", "HOG"),
]

df = pd.DataFrame(results)
pivot_acc = df.pivot(index="Features", columns="Model", values="Accuracy")
pivot_f1 = df.pivot(index="Features", columns="Model", values="Macro F1")

# Accuracy Bar Chart
pivot_acc.plot(kind="bar", title="Accuracy Comparison")
plt.ylim(0,1)
plt.grid()
plt.show()

# F1 Bar Chart
pivot_f1.plot(kind="bar", title="Macro F1 Comparison")
plt.ylim(0,1)
plt.grid()
plt.show()

# Confusion Matrices
for r in results:
    disp = ConfusionMatrixDisplay(confusion_matrix=r["Confusion Matrix"], display_labels=class_names)
    disp.plot(xticks_rotation=45)
    plt.title(f"{r['Model']} + {r['Features']}")
    plt.show()