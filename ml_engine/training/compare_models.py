
# ============================================================
# SOC-INTELLIGENT
# COMPARAISON DE 5 ALGORITHMES DE MACHINE LEARNING
# Train / Validation / Test indépendant
# Optimisation de la consommation mémoire
# ============================================================

import os
import gc
import time
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "ml_engine", "models")
RESULT_DIR = os.path.join(BASE_DIR, "ml_engine", "results")

CONFUSION_DIR = os.path.join(
    RESULT_DIR, "confusion_matrices"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(CONFUSION_DIR, exist_ok=True)

RANDOM_STATE = 42
N_JOBS = 2

# Plafonds d'échantillonnage
CLASS_LIMITS = {
    "Normal Traffic": 150000,
    "DoS": 100000,
    "DDoS": 100000,
    "Port Scanning": 70000,
    "Brute Force": 7320,
    "Web Attacks": 1714,
    "Bots": 1559
}

# ============================================================
# 2. CHARGEMENT DES LABELS ET SEPARATION
# ============================================================

print("\n[1/8] Chargement des labels...")

y_train = np.load(
    os.path.join(DATA_DIR, "y_train.npy")
)

label_encoder = joblib.load(
    os.path.join(DATA_DIR, "label_encoder.joblib")
)

labels = np.arange(len(label_encoder.classes_))
class_names = label_encoder.classes_

print("Nombre de classes :", len(class_names))
print("Classes :", list(class_names))

# Vérification des classes
if len(np.unique(y_train)) != len(class_names):
    raise ValueError("Certaines classes sont absentes du train.")

# Séparation stratifiée 80/20
train_indices, val_indices = train_test_split(
    np.arange(len(y_train)),
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_train
)

print("Train disponible :", len(train_indices))
print("Validation :", len(val_indices))

# ============================================================
# 3. CHARGEMENT DES FEATURES
# ============================================================

print("\n[2/8] Chargement de X_train...")

X_train = pd.read_csv(
    os.path.join(DATA_DIR, "X_train.csv"),
    dtype=np.float32
)

if len(X_train) != len(y_train):
    raise ValueError("X_train et y_train ne correspondent pas.")

if not np.isfinite(X_train.to_numpy()).all():
    raise ValueError("X_train contient des NaN ou infinis.")

print("Dimensions :", X_train.shape)

# ============================================================
# 4. ECHANTILLONNAGE EQUILIBRE
# ============================================================

print("\n[3/8] Echantillonnage des classes...")

rng = np.random.RandomState(RANDOM_STATE)

sampled_indices = []

for class_id, class_name in enumerate(class_names):

    limit = CLASS_LIMITS.get(class_name)

    if limit is None:
        raise ValueError(
            f"Classe non configurée : {class_name}"
        )

    # Indices de cette classe dans le pool d'entraînement
    available = train_indices[
        y_train[train_indices] == class_id
    ]

    n = min(limit, len(available))

    if n == 0:
        raise ValueError(
            f"Aucun exemple disponible pour {class_name}"
        )

    selected = rng.choice(
        available,
        size=n,
        replace=False
    )

    sampled_indices.append(selected)

    print(f"{class_name}: {n} exemples")

# Fusion et mélange
sampled_indices = np.concatenate(sampled_indices)
rng.shuffle(sampled_indices)

# Extraction des données
X_train_sample = X_train.iloc[
    sampled_indices
].to_numpy(dtype=np.float32, copy=True)

y_train_sample = y_train[sampled_indices].copy()

# Validation naturelle : aucun rééquilibrage
X_val = X_train.iloc[
    val_indices
].to_numpy(dtype=np.float32, copy=True)

y_val = y_train[val_indices].copy()

print("\nDataset entraînement :", X_train_sample.shape)
print("Dataset validation :", X_val.shape)

# Libération du DataFrame initial
del X_train
del sampled_indices
del train_indices
del val_indices
gc.collect()

# ============================================================
# 5. DEFINITION DES MODELES
# ============================================================

print("\n[4/8] Préparation des algorithmes...")

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            solver="lbfgs"
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=25,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=25,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    )
}

# XGBoost
try:
    from xgboost import XGBClassifier

    models["XGBoost"] = XGBClassifier(
        n_estimators=100,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(class_names),
        eval_metric="mlogloss",
        tree_method="hist",
        max_bin=128,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    )

except ImportError:
    print("XGBoost indisponible.")

# LightGBM
try:
    from lightgbm import LGBMClassifier

    models["LightGBM"] = LGBMClassifier(
        n_estimators=100,
        max_depth=12,
        learning_rate=0.1,
        class_weight="balanced",
        objective="multiclass",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbosity=-1
    )

except ImportError:
    print("LightGBM indisponible.")

print("\nAlgorithmes disponibles :", list(models.keys()))

# ============================================================
# 6. ENTRAINEMENT ET VALIDATION
# ============================================================

print("\n[5/8] Entraînement et validation...")

results = []

for name, model in models.items():

    print("\n" + "=" * 60)
    print("MODELE :", name)
    print("=" * 60)

    try:

        # Entraînement
        start = time.perf_counter()

        if name == "XGBoost":
            sample_weights = compute_sample_weight(
                class_weight="balanced",
                y=y_train_sample
            )

            model.fit(
                X_train_sample,
                y_train_sample,
                sample_weight=sample_weights
            )

            del sample_weights

        else:
            model.fit(
                X_train_sample,
                y_train_sample
            )

        training_time = time.perf_counter() - start

        # Prédiction validation
        start = time.perf_counter()

        y_pred = model.predict(X_val)

        inference_time = time.perf_counter() - start

        # Métriques
        metrics = {
            "Algorithm": name,

            "Accuracy": accuracy_score(
                y_val, y_pred
            ),

            "Precision_Weighted": precision_score(
                y_val, y_pred,
                average="weighted",
                zero_division=0
            ),

            "Recall_Weighted": recall_score(
                y_val, y_pred,
                average="weighted",
                zero_division=0
            ),

            "F1_Weighted": f1_score(
                y_val, y_pred,
                average="weighted",
                zero_division=0
            ),

            "Precision_Macro": precision_score(
                y_val, y_pred,
                average="macro",
                zero_division=0
            ),

            "Recall_Macro": recall_score(
                y_val, y_pred,
                average="macro",
                zero_division=0
            ),

            "F1_Macro": f1_score(
                y_val, y_pred,
                average="macro",
                zero_division=0
            ),

            "Training_Time_s": training_time,

            "Inference_Time_s": inference_time,

            "Inference_ms_per_sample":
                inference_time / len(X_val) * 1000
        }

        results.append(metrics)

        print("\nRésultats validation :")

        for key, value in metrics.items():
            if key != "Algorithm":
                print(f"{key}: {value:.4f}")

        # Rapport par classe
        report = classification_report(
            y_val,
            y_pred,
            labels=labels,
            target_names=class_names,
            zero_division=0
        )

        report_path = os.path.join(
            RESULT_DIR,
            name.lower().replace(" ", "_")
            + "_validation_report.txt"
        )

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)

        # Matrice de confusion validation
        cm = confusion_matrix(
            y_val,
            y_pred,
            labels=labels
        )

        fig, ax = plt.subplots(figsize=(12, 10))

        ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=class_names
        ).plot(
            ax=ax,
            xticks_rotation=45,
            cmap="Blues",
            colorbar=False
        )

        ax.set_title(
            f"Validation Confusion Matrix - {name}"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                CONFUSION_DIR,
                name.lower().replace(" ", "_")
                + "_validation.png"
            ),
            dpi=150
        )

        plt.close(fig)

        # Sauvegarde du modèle
        model_path = os.path.join(
            MODEL_DIR,
            name.lower().replace(" ", "_") + ".joblib"
        )

        joblib.dump(model, model_path)

        print("\nModèle sauvegardé :", model_path)

    except Exception as e:

        print(f"\nERREUR avec {name} : {e}")

    finally:
        gc.collect()

# ============================================================
# 7. COMPARAISON ET SELECTION DU GAGNANT
# ============================================================

print("\n[6/8] Comparaison des modèles...")

results_df = pd.DataFrame(results)

if results_df.empty:
    raise RuntimeError("Aucun modèle n'a terminé correctement.")

valid_results = results_df.sort_values(
    by="F1_Macro",
    ascending=False
).reset_index(drop=True)

comparison_path = os.path.join(
    RESULT_DIR,
    "comparison.csv"
)

valid_results.to_csv(
    comparison_path,
    index=False
)

print("\n========== COMPARAISON VALIDATION ==========")

print(
    valid_results[
        [
            "Algorithm",
            "Accuracy",
            "Precision_Macro",
            "Recall_Macro",
            "F1_Macro",
            "Training_Time_s",
            "Inference_ms_per_sample"
        ]
    ].to_string(index=False)
)

# Sélection basée uniquement sur la validation
best_model_name = valid_results.iloc[0]["Algorithm"]

best_model_path = os.path.join(
    MODEL_DIR,
    best_model_name.lower().replace(" ", "_")
    + ".joblib"
)

best_model = joblib.load(best_model_path)

# ============================================================
# 8. EVALUATION FINALE SUR LE TEST INDEPENDANT
# ============================================================

print("\n[7/8] Evaluation finale sur le jeu de test...")

del X_val
del y_val
del X_train_sample
del y_train_sample

gc.collect()

# Chargement du test uniquement maintenant
X_test = pd.read_csv(
    os.path.join(DATA_DIR, "X_test.csv"),
    dtype=np.float32
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_test.npy")
)

if hasattr(best_model, "feature_names_in_") \
        and X_test.shape[1] != len(best_model.feature_names_in_):
    raise ValueError("Le nombre de features de X_test est incompatible avec le modèle.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("X_test contient des NaN ou infinis.")

if len(X_test) != len(y_test):
    raise ValueError("X_test et y_test ne correspondent pas.")

print("Modèle sélectionné :", best_model_name)
print("Dimensions test :", X_test.shape)

start = time.perf_counter()

y_test_pred = best_model.predict(
    X_test.to_numpy(dtype=np.float32, copy=False)
)

test_inference_time = time.perf_counter() - start

test_metrics = {
    "Algorithm": best_model_name,
    "Accuracy": accuracy_score(y_test, y_test_pred),
    "Precision_Macro": precision_score(
        y_test, y_test_pred,
        average="macro", zero_division=0
    ),
    "Recall_Macro": recall_score(
        y_test, y_test_pred,
        average="macro", zero_division=0
    ),
    "F1_Macro": f1_score(
        y_test, y_test_pred,
        average="macro", zero_division=0
    ),
    "F1_Weighted": f1_score(
        y_test, y_test_pred,
        average="weighted", zero_division=0
    ),
    "Inference_Time_s": test_inference_time
}

print("\n========== RESULTATS TEST FINAL ==========")

for key, value in test_metrics.items():
    if key != "Algorithm":
        print(f"{key}: {value:.4f}")

# Rapport final
test_report = classification_report(
    y_test,
    y_test_pred,
    labels=labels,
    target_names=class_names,
    zero_division=0
)

with open(
    os.path.join(RESULT_DIR, "best_model_test_report.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write(test_report)

# Matrice finale
cm = confusion_matrix(
    y_test,
    y_test_pred,
    labels=labels
)

fig, ax = plt.subplots(figsize=(12, 10))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
).plot(
    ax=ax,
    xticks_rotation=45,
    cmap="Blues",
    colorbar=False
)

ax.set_title(
    f"Final Test Confusion Matrix - {best_model_name}"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        CONFUSION_DIR,
        "best_model_test.png"
    ),
    dpi=150
)

plt.close(fig)

# Sauvegarde du meilleur modèle sous son nom générique
joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "best_model.joblib")
)

with open(
    os.path.join(RESULT_DIR, "best_model.txt"),
    "w",
    encoding="utf-8"
) as f:

    f.write(f"Meilleur modèle : {best_model_name}\n")
    f.write("Critère de sélection : F1-Macro validation\n")
    f.write(f"F1-Macro validation : "
            f"{valid_results.iloc[0]['F1_Macro']:.4f}\n")
    f.write(f"F1-Macro test : {test_metrics['F1_Macro']:.4f}\n")

# Export des métriques du test
pd.DataFrame([test_metrics]).to_csv(
    os.path.join(RESULT_DIR, "best_model_test_metrics.csv"),
    index=False
)

# ============================================================
# FIN
# ============================================================

print("\n" + "=" * 60)
print("COMPARAISON TERMINEE")
print("=" * 60)

print("Modèles évalués :", len(valid_results))
print("Meilleur modèle :", best_model_name)
print("F1 Macro validation :",
      round(valid_results.iloc[0]["F1_Macro"], 4))
print("F1 Macro test :",
      round(test_metrics["F1_Macro"], 4))

print("\nRésultats :", RESULT_DIR)
print("Modèles :", MODEL_DIR)
print("Comparaison :", comparison_path)

del X_test
del y_test
del y_test_pred
gc.collect()
