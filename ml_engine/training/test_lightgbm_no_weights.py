
import os
import gc
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report
)
from lightgbm import LGBMClassifier

RANDOM_STATE = 42

DATA_DIR = "data/processed"
RESULTS_DIR = "ml_engine/results"

CLASS_NAMES = [
    "Bots", "Brute Force", "DDoS", "DoS",
    "Normal Traffic", "Port Scanning", "Web Attacks"
]

CLASS_LIMITS = {
    0: 1559,
    1: 7320,
    2: 100000,
    3: 100000,
    4: 150000,
    5: 70000,
    6: 1714
}

print("[1/4] Chargement des données...")

X = pd.read_csv(
    os.path.join(DATA_DIR, "X_train.csv"),
    dtype=np.float32
)

y = np.load(os.path.join(DATA_DIR, "y_train.npy"))

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

def sample_indices(indices, fold):
    rng = np.random.RandomState(RANDOM_STATE + fold)
    selected = []

    for class_id, limit in CLASS_LIMITS.items():
        class_indices = indices[y[indices] == class_id]
        n = min(len(class_indices), limit)

        selected.append(
            rng.choice(class_indices, n, replace=False)
        )

    selected = np.concatenate(selected)
    rng.shuffle(selected)
    return selected

results = []

print("\n[2/4] Test LightGBM sans pondération...")

for fold, (train_idx, val_idx) in enumerate(
    skf.split(X, y), start=1
):

    if fold not in [1, 3, 5]:
        continue

    print(f"\n========== FOLD {fold} ==========")

    sampled_idx = sample_indices(train_idx, fold)

    X_train = X.iloc[sampled_idx].to_numpy(dtype=np.float32)
    y_train = y[sampled_idx]

    X_val = X.iloc[val_idx].to_numpy(dtype=np.float32)
    y_val = y[val_idx]

    model = LGBMClassifier(
        n_estimators=100,
        max_depth=12,
        learning_rate=0.1,
        class_weight=None,
        objective="multiclass",
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbosity=-1
    )

    start = time.time()

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    f1 = f1_score(
        y_val, predictions,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(y_val, predictions)

    print("F1 Macro :", round(f1, 6))
    print("Accuracy :", round(accuracy, 6))
    print("Temps :", round(time.time() - start, 2), "secondes")

    print("\nRapport par classe :")
    print(classification_report(
        y_val,
        predictions,
        labels=list(range(7)),
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    results.append({
        "Fold": fold,
        "Configuration": "LightGBM_No_Weights",
        "F1_Macro": f1,
        "Accuracy": accuracy
    })

    del model, predictions
    del X_train, X_val, y_train, y_val
    gc.collect()

print("\n[3/4] Sauvegarde...")

df = pd.DataFrame(results)

df.to_csv(
    os.path.join(RESULTS_DIR, "lightgbm_no_weights.csv"),
    index=False
)

print("\n[4/4] RÉSULTATS")
print(df.to_string(index=False))
print("\nMoyenne F1 Macro :", round(df["F1_Macro"].mean(), 6))
print("Écart-type :", round(df["F1_Macro"].std(), 6))
print("\nTEST TERMINÉ.")
