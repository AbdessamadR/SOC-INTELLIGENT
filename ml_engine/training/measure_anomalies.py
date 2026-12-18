import pandas as pd
import numpy as np

X = pd.read_csv(
    "data/processed/X_train.csv",
    dtype=np.float64
)

print("========== MESURE DES ANOMALIES ==========")

# Valeurs négatives suspectes
negative_features = [
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
    "Flow Bytes/s"
]

for col in negative_features:
    count = (X[col] < 0).sum()
    print(f"{col}: {count} valeurs négatives")

# Valeurs -1 dans les variables temporelles
temporal_features = [
    "Flow IAT Min",
    "Flow IAT Max",
    "Flow IAT Mean",
    "Flow Duration"
]

for col in temporal_features:
    count = (X[col] == -1).sum()
    print(f"{col}: {count} valeurs égales à -1")

# Union des lignes concernées
mask = pd.Series(False, index=X.index)

for col in negative_features:
    mask |= X[col] < 0

for col in temporal_features:
    mask |= X[col] == -1

print("\n========== BILAN GLOBAL ==========")
print("Lignes affectées :", mask.sum())
print("Pourcentage :", round(mask.mean() * 100, 5), "%")
print("Lignes totales :", len(X))

print("\n========== DOUBLONS PARMI LES ANOMALIES ==========")
print("Doublons :", X.loc[mask].duplicated().sum())

print("\nDiagnostic terminé.")