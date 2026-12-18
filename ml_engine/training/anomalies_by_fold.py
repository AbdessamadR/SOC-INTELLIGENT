import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold

X = pd.read_csv(
    "data/processed/X_train.csv",
    dtype=np.float64
)

y = np.load("data/processed/y_train.npy")

negative_features = [
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
    "Flow Bytes/s"
]

temporal_features = [
    "Flow IAT Min",
    "Flow IAT Max",
    "Flow IAT Mean",
    "Flow Duration"
]

mask = pd.Series(False, index=X.index)

for col in negative_features:
    mask |= X[col] < 0

for col in temporal_features:
    mask |= X[col] == -1

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("========== ANOMALIES PAR FOLD ==========")

for fold, (_, val_idx) in enumerate(cv.split(X, y), 1):
    count = mask.iloc[val_idx].sum()
    total = len(val_idx)

    print(
        f"Fold {fold} | "
        f"Anomalies: {count} | "
        f"Total: {total} | "
        f"Pourcentage: {count / total * 100:.5f}%"
    )