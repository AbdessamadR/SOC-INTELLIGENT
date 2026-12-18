
import pandas as pd
import numpy as np

X = pd.read_csv(
    "data/processed/X_train.csv",
    dtype=np.float64
)

y = np.load("data/processed/y_train.npy")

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

class_names = {
    0: "Bots",
    1: "Brute Force",
    2: "DDoS",
    3: "DoS",
    4: "Normal Traffic",
    5: "Port Scanning",
    6: "Web Attacks"
}

print("\n========== ANOMALIES PAR CLASSE ==========")

for col in features:

    mask = X[col] < 0

    if mask.sum() == 0:
        continue

    print(f"\n--- {col} ---")
    print("Nombre :", int(mask.sum()))

    print(
        pd.Series(y[mask.to_numpy()])
        .map(class_names)
        .value_counts()
        .to_string()
    )

    print("\nExemples :")

    sample = X.loc[mask, features].head(5).copy()
    sample["Classe"] = [
        class_names[v] for v in y[np.where(mask.to_numpy())[0][:5]]
    ]

    print(sample.to_string())

print("\nInspection terminée.")
