
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

DATA = "data/processed/X_train.csv"
LABELS = "data/processed/y_train.npy"

cols = [
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward"
]

print("Chargement...")
X = pd.read_csv(DATA, usecols=cols)
y = np.load(LABELS)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for fold, (_, val_idx) in enumerate(skf.split(X, y), start=1):
    print(f"\n========== FOLD {fold} ==========")

    df = X.iloc[val_idx].copy()
    df["Classe"] = y[val_idx]

    for col in cols:
        print(f"\n--- {col} ---")
        print("Pourcentage -1 :",
              round((df[col] == -1).mean() * 100, 3), "%")
        print("Pourcentage 0 :",
              round((df[col] == 0).mean() * 100, 3), "%")

print("\nAnalyse terminée.")
