
from pathlib import Path
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "ml_engine" / "models" / "lightgbm.joblib"
FEATURES_PATH = BASE_DIR / "data" / "processed" / "feature_names.joblib"
X_TEST_PATH = BASE_DIR / "data" / "processed" / "X_test.csv"

OUTPUT_DIR = BASE_DIR / "ml_engine" / "explainability" / "results"

MAX_BACKGROUND = 1000
MAX_EXPLAIN = 2000
RANDOM_STATE = 42


class SHAPExplainer:

    def __init__(self):
        print("Initialisation du SHAP Explainer...")

        self.model = joblib.load(MODEL_PATH)
        self.feature_names = joblib.load(FEATURES_PATH)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        self.explainer = shap.TreeExplainer(self.model)

        print("Modele :", type(self.model).__name__)
        print("Features :", len(self.feature_names))
        print("SHAP :", shap.__version__)
        print("Explainer pret.")

    def load_data(self):
        X = pd.read_csv(X_TEST_PATH)

        missing = [
            col for col in self.feature_names
            if col not in X.columns
        ]

        if missing:
            raise ValueError(f"Features manquantes : {missing}")

        X = X[self.feature_names].copy()
        X = X.apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)

        if X.isna().any().any():
            raise ValueError("Valeurs invalides dans les donnees.")

        return X

    def calculate_global_importance(self, X=None):
        print("\nCalcul des valeurs SHAP globales...")

        if X is None:
            X = self.load_data()

        sample_size = min(MAX_EXPLAIN, len(X))

        X_sample = X.sample(
            n=sample_size,
            random_state=RANDOM_STATE
        )

        shap_values = self.explainer.shap_values(X_sample)

        if isinstance(shap_values, list):
            values = np.stack(shap_values, axis=0)
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            if shap_values.shape[1] == len(self.feature_names):
                values = np.transpose(shap_values, (2, 0, 1))
            else:
                values = shap_values
        else:
            raise ValueError(
                f"Format SHAP multiclasses inattendu : "
                f"{np.asarray(shap_values).shape}"
            )

        importance = np.mean(np.abs(values), axis=(0, 1))

        result = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": importance
        })

        result = result.sort_values(
            "mean_abs_shap",
            ascending=False
        )

        output_path = OUTPUT_DIR / "global_feature_importance.csv"
        result.to_csv(output_path, index=False)

        print("\n=== TOP 15 FEATURES ===")
        print(result.head(15).to_string(index=False))

        return result

    def explain_prediction(self, X, index=0):
        if index < 0 or index >= len(X):
            raise IndexError("Index de prediction invalide.")

        sample = X.iloc[[index]]
        prediction = int(self.model.predict(sample)[0])

        encoder_path = (
            BASE_DIR / "data" / "processed" / "label_encoder.joblib"
        )
        encoder = joblib.load(encoder_path)
        predicted_class = encoder.inverse_transform([prediction])[0]

        shap_values = self.explainer.shap_values(sample)

        if isinstance(shap_values, list):
            class_values = shap_values[prediction][0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            if shap_values.shape[1] == len(self.feature_names):
                class_values = shap_values[0, :, prediction]
            else:
                class_values = shap_values[prediction, 0, :]
        else:
            raise ValueError("Format SHAP individuel inattendu.")

        explanation = pd.DataFrame({
            "feature": self.feature_names,
            "value": sample.iloc[0].values,
            "shap_value": class_values
        })

        explanation["abs_shap"] = explanation["shap_value"].abs()

        explanation = explanation.sort_values(
            "abs_shap",
            ascending=False
        )

        print("\n=== EXPLICATION INDIVIDUELLE ===")
        print("Classe predite :", predicted_class)
        print("\nCaracteristiques les plus influentes :")
        print(explanation.head(10).to_string(index=False))

        return explanation

    def plot_global_importance(self, importance, top_n=20):
        data = importance.head(top_n).sort_values("mean_abs_shap")

        plt.figure(figsize=(10, 8))
        plt.barh(data["feature"], data["mean_abs_shap"])
        plt.xlabel("Mean absolute SHAP value")
        plt.title("Global SHAP Feature Importance")
        plt.tight_layout()

        path = OUTPUT_DIR / "global_shap_importance.png"
        plt.savefig(path, dpi=150)
        plt.close()

        print("\nGraphique sauvegarde :", path)

    def plot_class_importance(self, X=None):
        if X is None:
            X = self.load_data()

        X_sample = X.sample(
            n=min(500, len(X)),
            random_state=RANDOM_STATE
        )

        shap_values = self.explainer.shap_values(X_sample)

        shap.summary_plot(
            shap_values,
            X_sample,
            feature_names=self.feature_names,
            show=False,
            max_display=15
        )

        path = OUTPUT_DIR / "shap_summary.png"
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()

        print("Summary plot sauvegarde :", path)


if __name__ == "__main__":
    explainer = SHAPExplainer()

    X = explainer.load_data()

    importance = explainer.calculate_global_importance(X)

    explainer.plot_global_importance(importance)

    explainer.explain_prediction(X, index=0)

    explainer.plot_class_importance(X)

    print("\nSHAP EXPLANATION TERMINEE.")
