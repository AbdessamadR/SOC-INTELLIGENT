
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "ml_engine" / "models" / "lightgbm.joblib"
ENCODER_PATH = BASE_DIR / "data" / "processed" / "label_encoder.joblib"
FEATURES_PATH = BASE_DIR / "data" / "processed" / "feature_names.joblib"

BOTS_THRESHOLD = 0.95
NORMAL_CLASS = "Normal Traffic"
BOTS_CLASS = "Bots"


class DetectionEngine:

    def __init__(self):

        print("Chargement du moteur de detection...")

        self.model = joblib.load(MODEL_PATH)
        self.encoder = joblib.load(ENCODER_PATH)
        self.feature_names = joblib.load(FEATURES_PATH)

        self.classes = list(self.encoder.classes_)

        if self.model.n_features_in_ != len(self.feature_names):
            raise ValueError("Nombre de features incompatible avec le modele.")

        if list(self.model.classes_) != list(range(len(self.classes))):
            raise ValueError("Ordre des classes du modele incompatible.")

        print("Modele :", type(self.model).__name__)
        print("Features :", len(self.feature_names))
        print("Classes :", len(self.classes))
        print("Seuil Bots :", BOTS_THRESHOLD)
        print("Moteur pret.")

    def predict(self, flows):

        if not isinstance(flows, pd.DataFrame):
            raise TypeError("L'entree doit etre un DataFrame pandas.")

        if flows.empty:
            raise ValueError("Aucun flux reseau fourni.")

        missing = [
            col for col in self.feature_names
            if col not in flows.columns
        ]

        if missing:
            raise ValueError(f"Features manquantes : {missing}")

        # Respecter exactement l'ordre d'entrainement
        X = flows[self.feature_names].copy()

        # Verifier les valeurs numeriques
        X = X.apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)

        if X.isna().any().any():
            raise ValueError("Les donnees contiennent des valeurs invalides.")

        # Probabilites des 7 classes
        probabilities = self.model.predict_proba(X)

        results = []

        for i, probs in enumerate(probabilities):

            predicted_index = int(np.argmax(probs))
            predicted_class = self.classes[predicted_index]

            bots_threshold_applied = False

            # Ajustement specifique a la classe Bots
            if predicted_class == BOTS_CLASS:

                bots_index = self.classes.index(BOTS_CLASS)

                if probs[bots_index] < BOTS_THRESHOLD:

                    non_bots_indices = [
                        j for j, name in enumerate(self.classes)
                        if name != BOTS_CLASS
                    ]

                    predicted_index = max(
                        non_bots_indices,
                        key=lambda j: probs[j]
                    )

                    predicted_class = self.classes[predicted_index]
                    bots_threshold_applied = True

            confidence = float(probs[predicted_index])

            is_malicious = predicted_class != NORMAL_CLASS

            results.append({
                "predicted_class": predicted_class,
                "confidence": round(confidence, 6),
                "status": "MALICIOUS" if is_malicious else "NORMAL",
                "is_malicious": is_malicious,
                "bots_threshold_applied": bots_threshold_applied
            })

        return pd.DataFrame(results)
