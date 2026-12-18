import pandas as pd
import numpy as np

X = pd.read_csv("data/processed/X_train.csv")
y = np.load("data/processed/y_train.npy")

encoder = pd.read_csv(
    "data/raw/cicids2017_cleaned.csv",
    nrows=0
)

import joblib
le = joblib.load("data/processed/label_encoder.joblib")

df = pd.DataFrame({
    "Classe": le.inverse_transform(y),
    "Forward": X["Init_Win_bytes_forward"],
    "Backward": X["Init_Win_bytes_backward"]
})

print("========== INIT WINDOW PAR CLASSE ==========")

for col in ["Forward", "Backward"]:

    print(f"\n--- {col} ---")

    result = df.groupby("Classe")[col].agg(
        Total="count",
        Valeurs_negatives=lambda s: (s < 0).sum(),
        Valeurs_moins_un=lambda s: (s == -1).sum()
    )

    result["Pourcentage_-1"] = (
        result["Valeurs_moins_un"] / result["Total"] * 100
    )

    print(result.to_string())