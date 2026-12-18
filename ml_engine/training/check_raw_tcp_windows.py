import pandas as pd
import numpy as np

PATH = "data/raw/cicids2017_cleaned.csv"

cols = [
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "Attack Type"
]

df = pd.read_csv(PATH, usecols=cols, low_memory=False)

print("========== DATASET BRUT ==========")
print("Dimensions :", df.shape)

for col in cols[:2]:
    print(f"\n--- {col} ---")
    print("Valeurs -1 :", (df[col] == -1).sum())
    print("Valeurs négatives :", (df[col] < 0).sum())
    print("Valeurs nulles :", (df[col] == 0).sum())

print("\n========== PAR CLASSE ==========")

for col in cols[:2]:
    print(f"\n--- {col} ---")

    result = df.groupby("Attack Type")[col].agg(
        Total="count",
        Moins_un=lambda s: (s == -1).sum()
    )

    result["Pourcentage"] = result["Moins_un"] / result["Total"] * 100

    print(result.to_string())

print("\nVérification terminée.")