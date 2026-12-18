
import pandas as pd

# Chemin du dataset
DATA_PATH = "data/raw/cicids2017_cleaned.csv"

print("Chargement du dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)

print("\n========== DIMENSIONS ==========")
print(f"Nombre de lignes : {df.shape[0]}")
print(f"Nombre de colonnes : {df.shape[1]}")

print("\n========== COLONNES ==========")
print(df.columns.tolist())

print("\n========== APERÇU ==========")
print(df.head())

print("\n========== DISTRIBUTION DES LABELS ==========")
if "Attack Type" in df.columns:
    print(df["Attack Type"].value_counts())
else:
    print("Colonne Label introuvable.")

print("\n========== VALEURS MANQUANTES ==========")
print(df.isnull().sum().sum())

print("\n========== VALEURS INFINIES ==========")
print((df.select_dtypes(include="number").isin([float("inf"), float("-inf")])).sum().sum())
