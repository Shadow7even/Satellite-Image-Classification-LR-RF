import os
import sys
import json
import time
import traceback
import numpy as np
import cv2
import joblib
import requests
import zipfile
import urllib3
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from skimage.feature import hog

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_DIR             = os.path.join("data", "EuroSAT") 
PREFERRED_SAVE_DIR   = "models"
FALLBACK_SAVE_DIR    = "models_fallback"
SEED = 42
# ─────────────────────────────────────────────────────────────────────────────

# ── Step 0: Set up SAVE_DIR with fallback ────────────────────────────────────
def setup_save_dir(preferred, fallback):
    for candidate in (preferred, fallback):
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, ".write_test")
            with open(probe, "w") as f:
                f.write("ok")
            os.remove(probe)
            print(f"✓ SAVE_DIR: {candidate}")
            return candidate
        except Exception as e:
            print(f"⚠ Cannot use {candidate}: {type(e).__name__}: {e}")
    print("❌ Both preferred and fallback SAVE_DIRs failed. Exiting.")
    sys.exit(1)

SAVE_DIR = setup_save_dir(PREFERRED_SAVE_DIR, FALLBACK_SAVE_DIR)

# ── Step 0.5: Download Data if it doesn't exist ──────────────────────────────
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
url = "https://madm.dfki.de/files/sentinel/EuroSAT.zip"
zip_path = "EuroSAT.zip"

if not os.path.exists(DATA_DIR):
    print("=" * 60)
    print("STEP 0 — Downloading EuroSAT dataset...")
    os.makedirs("data", exist_ok=True)
    r = requests.get(url, stream=True, verify=False)
    with open(zip_path, 'wb') as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    print("  Extracting images...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("data")
    
    # EuroSAT unzips as a folder called '2750', let's rename it to 'EuroSAT'
    if os.path.exists(os.path.join("data", "2750")):
        os.rename(os.path.join("data", "2750"), DATA_DIR)
    print(f"✓ Dataset ready in: {DATA_DIR}")

# ── Step 1: Load Data ─────────────────────────────────────────────────────────
def load_eurosat_data(base_path):
    if not os.path.isdir(base_path):
        raise FileNotFoundError(f"DATA_DIR does not exist: {base_path}")
    images, labels = [], []
    class_names = sorted([d for d in os.listdir(base_path)
                          if os.path.isdir(os.path.join(base_path, d))])
    if not class_names:
        raise RuntimeError(f"No class subfolders found in {base_path}")
    for idx, class_name in enumerate(class_names):
        class_path = os.path.join(base_path, class_name)
        print(f"  Loading {class_name}...")
        for img_name in os.listdir(class_path):
            img = cv2.imread(os.path.join(class_path, img_name))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype('float32') / 255.0
            images.append(img)
            labels.append(idx)
    if not images:
        raise RuntimeError(f"No images loaded from {base_path}")
    return np.array(images), np.array(labels), class_names

print("=" * 60)
print("STEP 1 — Loading EuroSAT dataset into memory...")
try:
    X_raw, y, class_names = load_eurosat_data(DATA_DIR)
    print(f"Loaded {X_raw.shape[0]} images across {len(class_names)} classes.\n")
except Exception as e:
    print(f"❌ Data loading failed: {type(e).__name__}: {e}")
    sys.exit(1)

# ── Step 2: Split FIRST (by index), then extract features ────────────────────
print("=" * 60)
print("STEP 2 — Creating train/val/test split (70/15/15)...")
indices = np.arange(len(y))
idx_tr, idx_temp, ytr, ytemp = train_test_split(
    indices, y, test_size=0.30, stratify=y, random_state=SEED)
idx_v, idx_te, yv, yte = train_test_split(
    idx_temp, ytemp, test_size=0.50, stratify=ytemp, random_state=SEED)
print(f"Train: {len(idx_tr)}  Val: {len(idx_v)}  Test: {len(idx_te)}\n")

# ── Step 3: Feature Extraction ───────────────────────────────────────────────
print("=" * 60)
print("STEP 3 — Extracting features...")

X_flat   = X_raw.reshape(X_raw.shape[0], -1)
Xtr_flat = X_flat[idx_tr]
Xv_flat  = X_flat[idx_v]
Xte_flat = X_flat[idx_te]

pca = PCA(n_components=500, random_state=SEED)
Xtr_pca_500 = pca.fit_transform(Xtr_flat)
Xv_pca_500  = pca.transform(Xv_flat)
Xte_pca_500 = pca.transform(Xte_flat)

# Save PCA object so the analysis script can use exactly the same one
joblib.dump(pca, os.path.join(SAVE_DIR, "pca_500.pkl"))

Xtr_pca_100, Xv_pca_100, Xte_pca_100 = Xtr_pca_500[:, :100], Xv_pca_500[:, :100], Xte_pca_500[:, :100]
Xtr_pca_200, Xv_pca_200, Xte_pca_200 = Xtr_pca_500[:, :200], Xv_pca_500[:, :200], Xte_pca_500[:, :200]

def extract_hog(img):
    return hog(img, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), channel_axis=-1)

print("  Extracting HOG features...")
X_hog = np.array(joblib.Parallel(n_jobs=-1)(joblib.delayed(extract_hog)(img) for img in X_raw))
Xtr_hog, Xv_hog, Xte_hog = X_hog[idx_tr], X_hog[idx_v], X_hog[idx_te]

splits = {
    'flat':    (Xtr_flat,    Xv_flat,    Xte_flat),
    'pca_100': (Xtr_pca_100, Xv_pca_100, Xte_pca_100),
    'pca_200': (Xtr_pca_200, Xv_pca_200, Xte_pca_200),
    'pca_500': (Xtr_pca_500, Xv_pca_500, Xte_pca_500),
    'hog':     (Xtr_hog,     Xv_hog,     Xte_hog),
}

# ── Step 4: Training Helpers ─────────────────────────────────────────────────
def evaluate(model, X, y_true, label):
    y_pred = model.predict(X)
    acc = accuracy_score(y_true, y_pred)
    return y_pred, acc

def make_lr(): return Pipeline([('scaler', StandardScaler()), ('lr', LogisticRegression(solver='lbfgs', max_iter=2000))])
def make_rf(): return RandomForestClassifier(random_state=SEED, n_jobs=1)

LR_GRID      = {'lr__C': [0.1, 1.0, 10.0]}
LR_GRID_FLAT = {'lr__C': [0.1, 1.0]} 
RF_GRID_FAST = {'n_estimators': [100, 300], 'max_depth': [None, 20], 'min_samples_leaf': [1, 2, 4]}
RF_GRID_FULL = {'n_estimators': [100, 300, 500], 'max_depth': [None, 20, 50], 'min_samples_leaf': [1, 2, 4]}

results = {}

def safe_dump(obj, path):
    try:
        joblib.dump(obj, path)
        return True
    except: return False

def write_results_json():
    try:
        with open(os.path.join(SAVE_DIR, "results.json"), "w") as f: json.dump(results, f, indent=2)
    except: pass

# ── Step 5: Train all configurations ─────────────────────────────────────────
configs = [
    ('LR_flat',    'flat',    'lr', LR_GRID_FLAT),
    ('RF_flat',    'flat',    'rf', RF_GRID_FAST),
    ('LR_pca_100', 'pca_100', 'lr', LR_GRID),
    ('RF_pca_100', 'pca_100', 'rf', RF_GRID_FULL),
    ('LR_pca_200', 'pca_200', 'lr', LR_GRID),
    ('RF_pca_200', 'pca_200', 'rf', RF_GRID_FULL),
    ('LR_pca_500', 'pca_500', 'lr', LR_GRID),
    ('RF_pca_500', 'pca_500', 'rf', RF_GRID_FULL),
    ('LR_hog',     'hog',     'lr', LR_GRID),
    ('RF_hog',     'hog',     'rf', RF_GRID_FULL),
]

for label, feat_key, model_type, grid in configs:
    print(f"Training {label}...")
    try:
        Xtr, Xv, Xte = splits[feat_key]
        base = make_lr() if model_type == 'lr' else make_rf()
        gs = GridSearchCV(base, grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
        
        t0 = time.time()
        gs.fit(Xtr, ytr)
        train_time = time.time() - t0

        _, val_acc  = evaluate(gs.best_estimator_, Xv,  yv,  f"{label} [VAL]")
        _, test_acc = evaluate(gs.best_estimator_, Xte, yte, f"{label} [TEST]")

        save_path = os.path.join(SAVE_DIR, f"{label}.pkl")
        safe_dump(gs.best_estimator_, save_path)

        results[label] = {
            'cv_acc': float(gs.best_score_), 'val_acc': float(val_acc), 'test_acc': float(test_acc), 'train_time': float(train_time),
        }
    except Exception as e:
        results[label] = {'error': f"{type(e).__name__}: {e}"}
    write_results_json()

print("\n✓ Training Complete. Models saved to:", SAVE_DIR)