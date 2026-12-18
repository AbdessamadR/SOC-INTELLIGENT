
import os
import gc
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "ml_engine", "models")
RESULT_DIR = os.path.join(BASE_DIR, "ml_engine", "results")

RANDOM_STATE = 42

MODEL_PATH = os.path.join(MODEL_DIR, "lightgbm.joblib")
OUTPUT_CSV = os.path.join(
    RESULT_DIR, "bots_threshold_results.csv"
)
OUTPUT_REPORT = os.path.join(
    RESULT_DIR, "bots_threshold_report.txt"
)

# ============================================================
# 1. CHARGEMENT DU MODELE ET DES LABELS
# ============================================================

print("\n[1/5] Chargement du modèle LightGBM...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(MODEL_PATH)

model = joblib.load(MODEL_PATH)

label_encoder = joblib.load(
    os.path.join(DATA_DIR, "label_encoder.joblib")
)

class_names = label_encoder.classes_
bots_id = int(label_encoder.transform(["Bots"])[0])

model_classes = np.asarray(model.classes_)
bots_position = np.where(model_classes == bots_id)[0]

if len(bots_position) != 1:
    raise ValueError("Classe Bots introuvable dans le modèle.")

bots_position = int(bots_position[0])

non_bots_positions = np.where(model_classes != bots_id)[0]

print("Modèle chargé :", MODEL_PATH)
print("Classe Bots :", bots_id)

# ============================================================
# 2. RECONSTRUCTION EXACTE DE LA VALIDATION
# ============================================================

print("\n[2/5] Chargement des labels...")

y_train = np.load(
    os.path.join(DATA_DIR, "y_train.npy")
)

train_indices, val_indices = train_test_split(
    np.arange(len(y_train)),
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_train
)

y_val = y_train[val_indices].copy()

print("Validation :", len(y_val))

# ============================================================
# 3. EXTRACTION DES FEATURES DE VALIDATION
# ============================================================

print("\n[3/5] Chargement des features...")

X_train = pd.read_csv(
    os.path.join(DATA_DIR, "X_train.csv"),
    dtype=np.float32
)

if len(X_train) != len(y_train):
    raise ValueError("X_train et y_train incompatibles.")

X_val = X_train.iloc[
    val_indices
].to_numpy(dtype=np.float32, copy=True)

del X_train
del train_indices
del val_indices

gc.collect()

if not np.isfinite(X_val).all():
    raise ValueError("Valeurs NaN ou infinies dans X_val.")

print("Dimensions validation :", X_val.shape)

# ============================================================
# 4. PREDICTIONS ET OPTIMISATION DU SEUIL
# ============================================================

print("\n[4/5] Calcul des probabilités...")

probabilities = model.predict_proba(X_val)

if probabilities.shape[1] != len(model_classes):
    raise ValueError("Dimensions des probabilités incompatibles.")

# Prédiction multiclasses originale
baseline_predictions = model_classes[
    np.argmax(probabilities, axis=1)
]

# Seuils testés
thresholds = [
    0.00, 0.10, 0.20, 0.30, 0.40,
    0.50, 0.60, 0.70, 0.80, 0.90,
    0.95, 0.97, 0.99
]

results = []
report_lines = []

normal_id = int(
    label_encoder.transform(["Normal Traffic"])[0]
)

for threshold in thresholds:

    predictions = baseline_predictions.copy()

    # On modifie uniquement les observations
    # initialement prédites comme Bots.
    # Si leur probabilité Bots est insuffisante,
    # on choisit la meilleure classe non-Bots.

    mask = (
        (predictions == bots_id)
        & (probabilities[:, bots_position] < threshold)
    )

    if np.any(mask):
        non_bots_probabilities = probabilities[
            mask
        ][:, non_bots_positions]

        best_non_bots = np.argmax(
            non_bots_probabilities,
            axis=1
        )

        predictions[mask] = model_classes[
            non_bots_positions[best_non_bots]
        ]

    # Calcul des métriques Bots
    true_bots = (y_val == bots_id)
    predicted_bots = (predictions == bots_id)

    tp = int(np.sum(true_bots & predicted_bots))
    fp = int(np.sum(~true_bots & predicted_bots))
    fn = int(np.sum(true_bots & ~predicted_bots))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    # Faux positifs provenant du trafic normal
    normal_to_bots = int(
        np.sum((y_val == normal_id) & predicted_bots)
    )

    results.append({
        "Threshold": threshold,
        "Precision_Bots": precision,
        "Recall_Bots": recall,
        "F1_Bots": f1,
        "TP_Bots": tp,
        "FP_Bots": fp,
        "FN_Bots": fn,
        "Normal_to_Bots": normal_to_bots
    })

    report_lines.append(
        f"\n{'=' * 55}\n"
        f"SEUIL : {threshold:.2f}\n"
        f"{'=' * 55}\n"
        f"Precision Bots : {precision:.4f}\n"
        f"Recall Bots    : {recall:.4f}\n"
        f"F1 Bots        : {f1:.4f}\n"
        f"TP : {tp} | FP : {fp} | FN : {fn}\n"
        f"Trafic normal classe Bots : {normal_to_bots}\n"
    )

    print(
        f"Seuil {threshold:.2f} | "
        f"Precision={precision:.4f} | "
        f"Recall={recall:.4f} | "
        f"F1={f1:.4f} | "
        f"FP={fp}"
    )

# ============================================================
# 5. SAUVEGARDE DES RESULTATS
# ============================================================

print("\n[5/5] Sauvegarde...")

results_df = pd.DataFrame(results)

os.makedirs(RESULT_DIR, exist_ok=True)

results_df.to_csv(OUTPUT_CSV, index=False)

with open(
    OUTPUT_REPORT,
    "w",
    encoding="utf-8"
) as f:
    f.write("OPTIMISATION DU SEUIL BOTS - LIGHTGBM\n")
    f.write("Validation uniquement - random_state=42\n")
    f.write("\n")
    f.write(results_df.to_string(index=False))
    f.write("\n\n")
    f.write("DETAILS PAR SEUIL\n")
    f.write("".join(report_lines))

print("\n========== RESULTATS ==========")
print(results_df.to_string(index=False))

print("\nCSV :", OUTPUT_CSV)
print("Rapport :", OUTPUT_REPORT)

print("\nOptimisation terminee.")
print("Le modèle original n'a pas été modifié.")
print("Le jeu de test n'a pas été utilisé.")
