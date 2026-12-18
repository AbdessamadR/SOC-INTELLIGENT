
import os
import gc
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "ml_engine", "models")
RESULT_DIR = os.path.join(BASE_DIR, "ml_engine", "results")

MODEL_PATH = os.path.join(MODEL_DIR, "lightgbm.joblib")
THRESHOLD = 0.95

# ============================================================
# 1. CHARGEMENT
# ============================================================

print("\n[1/4] Chargement du modèle et des labels...")

model = joblib.load(MODEL_PATH)

label_encoder = joblib.load(
    os.path.join(DATA_DIR, "label_encoder.joblib")
)

class_names = label_encoder.classes_
bots_id = int(label_encoder.transform(["Bots"])[0])

model_classes = np.asarray(model.classes_)
bots_position = int(np.where(model_classes == bots_id)[0][0])
non_bots_positions = np.where(model_classes != bots_id)[0]

print("Modèle :", MODEL_PATH)
print("Seuil Bots :", THRESHOLD)

# ============================================================
# 2. CHARGEMENT DU TEST INDEPENDANT
# ============================================================

print("\n[2/4] Chargement du jeu de test...")

X_test = pd.read_csv(
    os.path.join(DATA_DIR, "X_test.csv"),
    dtype=np.float32
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_test.npy")
)

if len(X_test) != len(y_test):
    raise ValueError("X_test et y_test incompatibles.")

if X_test.shape[1] != 52:
    raise ValueError("Nombre de features inattendu.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Valeurs NaN ou infinies.")

print("Dimensions :", X_test.shape)

# ============================================================
# 3. PREDICTION ET AJUSTEMENT
# ============================================================

print("\n[3/4] Prédictions...")

probabilities = model.predict_proba(X_test)

baseline_predictions = model_classes[
    np.argmax(probabilities, axis=1)
]

adjusted_predictions = baseline_predictions.copy()

mask = (
    (adjusted_predictions == bots_id)
    & (probabilities[:, bots_position] < THRESHOLD)
)

if np.any(mask):

    non_bots_probabilities = probabilities[
        mask
    ][:, non_bots_positions]

    best_non_bots = np.argmax(
        non_bots_probabilities,
        axis=1
    )

    adjusted_predictions[mask] = model_classes[
        non_bots_positions[best_non_bots]
    ]

# ============================================================
# 4. COMPARAISON ET SAUVEGARDE
# ============================================================

print("\n[4/4] Comparaison des résultats...")

normal_id = int(
    label_encoder.transform(["Normal Traffic"])[0]
)

def calculate_metrics(y_true, predictions, name):

    true_bots = y_true == bots_id
    predicted_bots = predictions == bots_id

    tp = int(np.sum(true_bots & predicted_bots))
    fp = int(np.sum(~true_bots & predicted_bots))
    fn = int(np.sum(true_bots & ~predicted_bots))

    normal_to_bots = int(
        np.sum((y_true == normal_id) & predicted_bots)
    )

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1_bots = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "Configuration": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "F1_Macro": f1_score(
            y_true, predictions, average="macro"
        ),
        "Precision_Bots": precision,
        "Recall_Bots": recall,
        "F1_Bots": f1_bots,
        "TP_Bots": tp,
        "FP_Bots": fp,
        "FN_Bots": fn,
        "Normal_to_Bots": normal_to_bots
    }

baseline = calculate_metrics(
    y_test, baseline_predictions, "Seuil original"
)

adjusted = calculate_metrics(
    y_test, adjusted_predictions, "Seuil Bots 0.95"
)

comparison = pd.DataFrame([baseline, adjusted])

print("\n========== COMPARAISON TEST ==========")
print(comparison.to_string(index=False))

# Rapports détaillés
report_baseline = classification_report(
    y_test,
    baseline_predictions,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

report_adjusted = classification_report(
    y_test,
    adjusted_predictions,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

report_path = os.path.join(
    RESULT_DIR, "bots_threshold_test_report.txt"
)

with open(report_path, "w", encoding="utf-8") as f:
    f.write("EVALUATION DU SEUIL BOTS 0.95\n\n")
    f.write(comparison.to_string(index=False))
    f.write("\n\n--- RAPPORT ORIGINAL ---\n")
    f.write(report_baseline)
    f.write("\n\n--- RAPPORT SEUIL 0.95 ---\n")
    f.write(report_adjusted)

comparison.to_csv(
    os.path.join(RESULT_DIR, "bots_threshold_test_comparison.csv"),
    index=False
)

# Matrices de confusion
cm_baseline = confusion_matrix(
    y_test, baseline_predictions,
    labels=np.arange(len(class_names))
)

cm_adjusted = confusion_matrix(
    y_test, adjusted_predictions,
    labels=np.arange(len(class_names))
)

np.savetxt(
    os.path.join(RESULT_DIR, "bots_threshold_cm_original.csv"),
    cm_baseline,
    delimiter=",",
    fmt="%d"
)

np.savetxt(
    os.path.join(RESULT_DIR, "bots_threshold_cm_095.csv"),
    cm_adjusted,
    delimiter=",",
    fmt="%d"
)

print("\nRapport :", report_path)
print("Evaluation terminee.")
print("Le modèle LightGBM original reste intact.")

del X_test, probabilities
gc.collect()
