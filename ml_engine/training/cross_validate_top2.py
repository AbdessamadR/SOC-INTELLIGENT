
import os
import gc
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier

# =====================================================
# CONFIGURATION
# =====================================================

RANDOM_STATE = 42
N_SPLITS = 5
N_JOBS = 2

DATA_DIR = "data/processed"
RESULTS_DIR = "ml_engine/results"

os.makedirs(RESULTS_DIR, exist_ok=True)

# Limites identiques à l'expérience précédente.
# Encodage : Bots=0, Brute Force=1, DDoS=2,
# DoS=3, Normal Traffic=4, Port Scanning=5,
# Web Attacks=6.

CLASS_LIMITS = {
    0: 1559,
    1: 7320,
    2: 100000,
    3: 100000,
    4: 150000,
    5: 70000,
    6: 1714
}

# =====================================================
# CHARGEMENT
# =====================================================

print("\n[1/4] Chargement des données...")

X = pd.read_csv(
    os.path.join(DATA_DIR, "X_train.csv"),
    dtype=np.float32
)

y = np.load(os.path.join(DATA_DIR, "y_train.npy"))

if len(X) != len(y):
    raise ValueError("X_train et y_train ont des tailles différentes.")

print("Dimensions :", X.shape)
print("Classes :", np.unique(y))

# =====================================================
# ÉCHANTILLONNAGE DU FOLD D'ENTRAÎNEMENT
# =====================================================

def sample_training_indices(indices, y, fold_number):
    rng = np.random.RandomState(RANDOM_STATE + fold_number)
    selected = []

    for class_id, limit in CLASS_LIMITS.items():
        class_indices = indices[y[indices] == class_id]

        n = min(len(class_indices), limit)

        chosen = rng.choice(
            class_indices,
            size=n,
            replace=False
        )

        selected.append(chosen)

    selected = np.concatenate(selected)
    rng.shuffle(selected)

    return selected

# =====================================================
# MODÈLES
# =====================================================

def create_models():
    return {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=25,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=100,
            max_depth=12,
            learning_rate=0.1,
            class_weight="balanced",
            objective="multiclass",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            verbosity=-1
        )
    }

# =====================================================
# VALIDATION CROISÉE
# =====================================================

print("\n[2/4] Démarrage de la validation croisée 5-fold...")

skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

results = []

for fold, (train_idx, val_idx) in enumerate(
    skf.split(X, y), start=1
):

    print(f"\n========== FOLD {fold}/{N_SPLITS} ==========")

    start_fold = time.time()

    # Échantillonnage uniquement sur le fold train
    sampled_idx = sample_training_indices(
        train_idx, y, fold
    )

    X_train_fold = X.iloc[sampled_idx].to_numpy(
        dtype=np.float32
    )
    y_train_fold = y[sampled_idx]

    # Validation naturelle : aucune réduction
    X_val_fold = X.iloc[val_idx].to_numpy(
        dtype=np.float32
    )
    y_val_fold = y[val_idx]

    print("Train :", X_train_fold.shape)
    print("Validation :", X_val_fold.shape)

    for model_name, model in create_models().items():

        print(f"\nEntraînement : {model_name}")
        start_model = time.time()

        model.fit(X_train_fold, y_train_fold)

        predictions = model.predict(X_val_fold)

        f1_macro = f1_score(
            y_val_fold,
            predictions,
            average="macro",
            zero_division=0
        )

        accuracy = accuracy_score(
            y_val_fold,
            predictions
        )

        duration = time.time() - start_model

        results.append({
            "Fold": fold,
            "Model": model_name,
            "F1_Macro": f1_macro,
            "Accuracy": accuracy,
            "Training_Time": duration
        })

        print(f"F1 Macro : {f1_macro:.6f}")
        print(f"Accuracy : {accuracy:.6f}")
        print(f"Temps : {duration:.2f} secondes")

        del model, predictions
        gc.collect()

    del X_train_fold, y_train_fold
    del X_val_fold, y_val_fold
    gc.collect()

    print(
        f"\nDurée du fold : "
        f"{time.time() - start_fold:.2f} secondes"
    )

# =====================================================
# SYNTHÈSE
# =====================================================

print("\n[3/4] Calcul des moyennes et écarts-types...")

df = pd.DataFrame(results)

summary = df.groupby("Model").agg(
    F1_Macro_Mean=("F1_Macro", "mean"),
    F1_Macro_Std=("F1_Macro", "std"),
    Accuracy_Mean=("Accuracy", "mean"),
    Accuracy_Std=("Accuracy", "std"),
    Training_Time_Mean=("Training_Time", "mean")
).reset_index()

summary = summary.sort_values(
    "F1_Macro_Mean",
    ascending=False
)

# =====================================================
# SAUVEGARDE
# =====================================================

df.to_csv(
    os.path.join(RESULTS_DIR, "cross_validation_5fold.csv"),
    index=False
)

summary.to_csv(
    os.path.join(RESULTS_DIR, "cross_validation_summary.csv"),
    index=False
)

with open(
    os.path.join(RESULTS_DIR, "cross_validation_report.txt"),
    "w",
    encoding="utf-8"
) as f:

    f.write("VALIDATION CROISÉE STRATIFIÉE 5-FOLD\n\n")
    f.write(summary.to_string(index=False))
    f.write("\n\nRésultats détaillés :\n")
    f.write(df.to_string(index=False))

print("\n[4/4] RÉSULTATS FINAUX")
print("\n", summary.to_string(index=False))

print("\nFichiers sauvegardés dans :", RESULTS_DIR)
print("VALIDATION CROISÉE TERMINÉE.")
