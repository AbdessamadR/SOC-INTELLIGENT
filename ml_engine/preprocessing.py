
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# =====================================
# CONFIGURATION
# =====================================

DATA_PATH = "data/raw/cicids2017_cleaned.csv"
OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================
# 1. CHARGEMENT
# =====================================

print("Chargement du dataset...")

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dimensions initiales :", df.shape)

# =====================================
# 2. NETTOYAGE
# =====================================

df.columns = df.columns.str.strip()

# Remplacer les valeurs infinies par NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Supprimer les lignes incomplètes
df.dropna(inplace=True)

# Supprimer les doublons
df.drop_duplicates(inplace=True)

print("Dimensions après nettoyage :", df.shape)

# =====================================
# 3. SEPARATION FEATURES / TARGET
# =====================================

TARGET = "Attack Type"

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(str).str.strip()

# Vérifier les types numériques
X = X.apply(pd.to_numeric, errors="coerce")

# Nettoyage après conversion
X.replace([np.inf, -np.inf], np.nan, inplace=True)

valid_rows = X.notna().all(axis=1)

X = X.loc[valid_rows]
y = y.loc[valid_rows]

# =====================================
# 4. ENCODAGE DES CLASSES
# =====================================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

print("\nClasses détectées :")

for index, label in enumerate(encoder.classes_):
    print(index, ":", label)

# =====================================
# 5. DIVISION TRAIN / TEST
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("\nDimensions entraînement :", X_train.shape)
print("Dimensions test :", X_test.shape)

# =====================================
# 6. SAUVEGARDE
# =====================================

X_train.to_csv(
    f"{OUTPUT_DIR}/X_train.csv",
    index=False
)

X_test.to_csv(
    f"{OUTPUT_DIR}/X_test.csv",
    index=False
)

np.save(f"{OUTPUT_DIR}/y_train.npy", y_train)
np.save(f"{OUTPUT_DIR}/y_test.npy", y_test)

joblib.dump(
    encoder,
    f"{OUTPUT_DIR}/label_encoder.joblib"
)

joblib.dump(
    list(X.columns),
    f"{OUTPUT_DIR}/feature_names.joblib"
)

print("\nPrétraitement terminé avec succès !")
print("Fichiers enregistrés dans :", OUTPUT_DIR)
