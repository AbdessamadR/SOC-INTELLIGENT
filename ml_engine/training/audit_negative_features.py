import pandas as pd
import numpy as np

X = pd.read_csv("data/processed/X_train.csv")

print("========== AUDIT GLOBAL ==========")

results = []

for col in X.columns:
    count = (X[col] < 0).sum()

    if count > 0:
        results.append({
            "Feature": col,
            "Valeurs négatives": count,
            "Minimum": X[col].min(),
            "Maximum": X[col].max(),
            "Valeurs égales à -1": (X[col] == -1).sum()
        })

result = pd.DataFrame(results)

if not result.empty:
    print(result.to_string(index=False))
else:
    print("Aucune valeur négative.")

print("\nNombre total de features :", X.shape[1])
print("Audit terminé.")