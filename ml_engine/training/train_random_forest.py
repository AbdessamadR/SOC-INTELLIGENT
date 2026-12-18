
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)

# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "ml_engine", "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# Nombre maximum d'exemples par classe pour l'entraînement
CLASS_LIMITS = {
    "Normal Traffic": 250000,
    "DoS": 100000,
    "DDoS": 100000,
    "Port Scanning": 75000,
    "Brute Force": 10000,
    "Web Attacks": 5000,
    "Bots": 5000
}

RANDOM_STATE = 42

# =====================================================
# 2. CHARGEMENT DES DONNEES
# =====================================================

print("\n[1/6] Chargement des données...")

X_train = pd.read_csv(
    os.path.join(DATA_DIR, "X_train.csv")
)

X_test = pd.read_csv(
    os.path.join(DATA_DIR, "X_test.csv")
)

y_train = np.load(
    os.path.join(DATA_DIR, "y_train.npy")
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_test.npy")
)

label_encoder = joblib.load(
    os.path.join(DATA_DIR, "label_encoder.joblib")
)

print("Train :", X_train.shape)
print("Test  :", X_test.shape)

# Vérification de la cohérence des dimensions
assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)

# =====================================================
# 3. REDUCTION DU DATASET
# =====================================================

print("\n[2/6] Échantillonnage des classes...")

y_names = label_encoder.inverse_transform(y_train)

train_df = X_train.copy()
train_df["target"] = y_train
train_df["class_name"] = y_names

sampled_parts = []

for class_name, limit in CLASS_LIMITS.items():

    class_data = train_df[
        train_df["class_name"] == class_name
    ]

    if class_data.empty:
        print(f"Attention : classe absente : {class_name}")
        continue

    n = min(limit, len(class_data))

    sampled = class_data.sample(
        n=n,
        random_state=RANDOM_STATE
    )

    sampled_parts.append(sampled)

    print(f"{class_name}: {n} exemples")

train_sample = pd.concat(
    sampled_parts,
    ignore_index=True
)

X_train_sample = train_sample.drop(
    columns=["target", "class_name"]
)

y_train_sample = train_sample["target"].to_numpy()

# Mélanger les observations
shuffle = np.random.RandomState(RANDOM_STATE).permutation(
    len(X_train_sample)
)

X_train_sample = X_train_sample.iloc[shuffle]
y_train_sample = y_train_sample[shuffle]

print("Taille finale :", X_train_sample.shape)

# =====================================================
# 4. ENTRAINEMENT RANDOM FOREST
# =====================================================

print("\n[3/6] Entraînement du modèle Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=25,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1
)

start_time = time.time()

model.fit(
    X_train_sample,
    y_train_sample
)

training_time = time.time() - start_time

print(f"Temps d'entraînement : {training_time:.2f} secondes")

# =====================================================
# 5. EVALUATION
# =====================================================

print("\n[4/6] Évaluation du modèle...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

print("\n========== RESULTATS ==========")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")

print("\nRapport de classification :")

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(label_encoder.classes_)),
    target_names=label_encoder.classes_,
    zero_division=0
)

print(report)

# =====================================================
# 6. SAUVEGARDE
# =====================================================

print("\n[5/6] Sauvegarde du modèle...")

model_path = os.path.join(
    MODEL_DIR,
    "random_forest.joblib"
)

joblib.dump(model, model_path)

# Sauvegarder les métriques
metrics = {
    "accuracy": accuracy,
    "precision_weighted": precision,
    "recall_weighted": recall,
    "f1_weighted": f1,
    "training_time_seconds": training_time
}

joblib.dump(
    metrics,
    os.path.join(RESULT_DIR, "random_forest_metrics.joblib")
)

with open(
    os.path.join(RESULT_DIR, "classification_report.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

# Matrice de confusion
print("\n[6/6] Génération de la matrice de confusion...")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(label_encoder.classes_))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_
)

fig, ax = plt.subplots(figsize=(12, 10))

display.plot(
    ax=ax,
    xticks_rotation=45,
    cmap="Blues",
    colorbar=True
)

plt.title("Matrice de confusion - Random Forest")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "random_forest_confusion_matrix.png"),
    dpi=200
)

plt.close()

print("\n================================")
print("ENTRAINEMENT TERMINE")
print("Modèle :", model_path)
print("Rapport :", os.path.join(RESULT_DIR, "classification_report.txt"))
print("Matrice :", os.path.join(RESULT_DIR, "random_forest_confusion_matrix.png"))
print("================================")
