
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from lightgbm import LGBMClassifier

RANDOM_STATE = 42
DATA_DIR = "data/processed"
RESULTS_DIR = "ml_engine/results"

CLASS_NAMES = [
    "Bots",
    "Brute Force",
    "DDoS",
    "DoS",
    "Normal Traffic",
    "Port Scanning",
    "Web Attacks"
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

def sample_training_indices(indices, fold):
    rng = np.random.RandomState(RANDOM_STATE + fold)
    selected = []

    for class_id, limit in CLASS_LIMITS.items():
        class_indices = indices[y[indices] == class_id]
        n = min(len(class_indices), limit)

        selected.append(
            rng.choice(class_indices, size=n, replace=False)
        )

    selected = np.concatenate(selected)
    rng.shuffle(selected)
    return selected

print("[2/4] Diagnostic des folds 1, 3 et 5...")

all_reports = []

for fold, (train_idx, val_idx) in enumerate(
    skf.split(X, y), start=1
):

    if fold not in [1, 3, 5]:
        continue

    print(f"\n========== FOLD {fold} ==========")

    sampled_idx = sample_training_indices(train_idx, fold)

    X_train = X.iloc[sampled_idx].to_numpy(dtype=np.float32)
    y_train = y[sampled_idx]

    X_val = X.iloc[val_idx].to_numpy(dtype=np.float32)
    y_val = y[val_idx]

    model = LGBMClassifier(
        n_estimators=100,
        max_depth=12,
        learning_rate=0.1,
        class_weight="balanced",
        objective="multiclass",
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbosity=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    print("\nF1 Macro:",
          round(
              __import__("sklearn.metrics", fromlist=["f1_score"])
              .f1_score(y_val, predictions, average="macro"),
              6
          ))

    report = classification_report(
        y_val,
        predictions,
        labels=list(range(7)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print("\nRapport par classe :")
    print(
        classification_report(
            y_val,
            predictions,
            labels=list(range(7)),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_val, predictions, labels=list(range(7))
    )

    print("Matrice de confusion :")
    print(pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ))

    for class_name in CLASS_NAMES:
        all_reports.append({
            "Fold": fold,
            "Class": class_name,
            "Precision": report[class_name]["precision"],
            "Recall": report[class_name]["recall"],
            "F1": report[class_name]["f1-score"],
            "Support": report[class_name]["support"]
        })

    del model, X_train, X_val, y_train, y_val

print("\n[3/4] Sauvegarde des rapports...")

pd.DataFrame(all_reports).to_csv(
    os.path.join(RESULTS_DIR, "lightgbm_cv_class_diagnostic.csv"),
    index=False
)

print("\n[4/4] Diagnostic terminé.")
print("Fichier : lightgbm_cv_class_diagnostic.csv")
