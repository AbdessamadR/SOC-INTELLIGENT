
import pandas as pd
import numpy as np

X = pd.read_csv(
    "data/processed/X_train.csv",
    dtype=np.float64
)

features = [
    "Fwd Header Length",
    "Flow Bytes/s",
    "Bwd Header Length",
    "min_seg_size_forward",
    "Flow IAT Min",
    "Flow IAT Max",
    "Flow IAT Mean",
    "Flow Duration"
]

print("\n========== DIAGNOSTIC DES VALEURS EXTRÊMES ==========")

for col in features:

    s = X[col]

    print(f"\n--- {col} ---")
    print("Min :", s.min())
    print("Max :", s.max())
    print("Négatifs :", (s < 0).sum())
    print("Zéros :", (s == 0).sum())
    print("Valeurs distinctes :", s.nunique())

    print("\n1 % quantile :", s.quantile(0.01))
    print("50 % quantile :", s.quantile(0.50))
    print("99 % quantile :", s.quantile(0.99))
    print("99.9 % quantile :", s.quantile(0.999))

print("\nDiagnostic terminé.")
