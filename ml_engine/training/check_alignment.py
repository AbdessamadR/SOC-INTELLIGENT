import numpy as np
import pandas as pd
import joblib

X = pd.read_csv("data/processed/X_train.csv")
y = np.load("data/processed/y_train.npy")

encoder = joblib.load("data/processed/label_encoder.joblib")
features = joblib.load("data/processed/feature_names.joblib")

print("========== ALIGNEMENT ==========")

print("Nombre de lignes X :", len(X))
print("Nombre de labels y :", len(y))

print("Nombre de colonnes X :", X.shape[1])
print("Nombre de features sauvegardées :", len(features))

print("Ordre des colonnes correct :", list(X.columns) == features)

print("Labels valides :", set(np.unique(y)).issubset(
    set(range(len(encoder.classes_)))
))

print("\n========== PREMIÈRES LIGNES ==========")

print(X.head(3).to_string(index=False))
print("Labels :", y[:3])

print("\n========== RÉSULTAT ==========")

if len(X) == len(y) and X.shape[1] == len(features):
    print("Dimensions cohérentes.")
else:
    print("ATTENTION : incohérence détectée.")