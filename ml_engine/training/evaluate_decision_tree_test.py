
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

MODEL_PATH = "ml_engine/models/decision_tree.joblib"
X_PATH = "data/processed/X_test.csv"
Y_PATH = "data/processed/y_test.npy"
ENCODER_PATH = "data/processed/label_encoder.joblib"
OUTPUT_DIR = "ml_engine/results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("1. Chargement du modèle...")
model = joblib.load(MODEL_PATH)

print("2. Chargement du jeu de test...")
X_test = pd.read_csv(X_PATH)
y_test = np.load(Y_PATH)

encoder = joblib.load(ENCODER_PATH)
class_names = encoder.classes_

print("Dimensions :", X_test.shape)
print("Nombre de classes :", len(class_names))

print("3. Prédictions...")
y_pred = model.predict(X_test)

print("4. Calcul des métriques...")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)
f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

print("\n========== DECISION TREE : TEST ==========")
print(f"Accuracy       : {accuracy:.6f}")
print(f"Precision      : {precision:.6f}")
print(f"Recall         : {recall:.6f}")
print(f"F1 Macro       : {f1:.6f}")
print("\n", report)

metrics = pd.DataFrame([{
    "Model": "Decision Tree",
    "Accuracy": accuracy,
    "Precision_Macro": precision,
    "Recall_Macro": recall,
    "F1_Macro": f1
}])

metrics.to_csv(
    f"{OUTPUT_DIR}/decision_tree_test_metrics.csv",
    index=False
)

with open(
    f"{OUTPUT_DIR}/decision_tree_test_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

cm = confusion_matrix(
    y_test, y_pred, labels=np.arange(len(class_names))
)

pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
).to_csv(
    f"{OUTPUT_DIR}/decision_tree_test_confusion_matrix.csv"
)

print("\nRapports sauvegardés.")
print("Évaluation terminée.")
