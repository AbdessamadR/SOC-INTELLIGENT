
import json
import uuid
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

ALERTS_DIR = BASE_DIR / "data" / "alerts"
ALERTS_FILE = ALERTS_DIR / "alerts.json"

ALERTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# CLASSIFICATION DE LA GRAVITE
# ==========================================

SEVERITY_LEVELS = {
    "Bots": "HIGH",
    "Brute Force": "HIGH",
    "DDoS": "CRITICAL",
    "DoS": "HIGH",
    "Port Scanning": "MEDIUM",
    "Web Attacks": "CRITICAL",
    "Normal Traffic": "INFO"
}


class AlertManager:

    def __init__(self):
        ALERTS_DIR.mkdir(parents=True, exist_ok=True)
        print("Gestionnaire d'alertes initialise.")

    def determine_severity(self, attack_type):
        return SEVERITY_LEVELS.get(attack_type, "MEDIUM")

    @staticmethod
    def make_json_safe(value):
        """Convertit les valeurs Pandas/Numpy en valeurs JSON."""

        if value is None:
            return None

        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        if hasattr(value, "isoformat"):
            return value.isoformat()

        if hasattr(value, "item"):
            return value.item()

        return value

    def create_alert(self, detection, flow=None, flow_index=None):

        attack_type = detection["predicted_class"]

        if attack_type == "Normal Traffic":
            return None

        alert = {
            "alert_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "attack_type": attack_type,
            "severity": self.determine_severity(attack_type),
            "confidence": float(detection["confidence"]),
            "status": "NEW",
            "source": "LightGBM",
            "description": (
                f"Activite suspecte detectee : {attack_type}"
            )
        }

        # Conserver le contexte du flux original
        if flow is not None:

            alert["flow_index"] = flow_index

            alert["flow_context"] = {
                str(column): self.make_json_safe(value)
                for column, value in flow.items()
            }

        return alert

    def save_alerts(self, alerts):

        if not alerts:
            return 0

        existing_alerts = []

        if ALERTS_FILE.exists():

            try:
                with open(ALERTS_FILE, "r", encoding="utf-8") as file:
                    existing_alerts = json.load(file)

                if not isinstance(existing_alerts, list):
                    raise ValueError("Format JSON invalide.")

            except (json.JSONDecodeError, ValueError):
                raise RuntimeError(
                    "Historique des alertes invalide. "
                    "Aucune donnee n'a ete ecrasee."
                )

        existing_alerts.extend(alerts)

        temp_file = ALERTS_FILE.with_suffix(".tmp")

        with open(temp_file, "w", encoding="utf-8") as file:
            json.dump(
                existing_alerts,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        temp_file.replace(ALERTS_FILE)

        return len(alerts)

    def process_detections(self, detections, flows=None):

        if not isinstance(detections, pd.DataFrame):
            raise TypeError(
                "Les detections doivent etre un DataFrame."
            )

        required_columns = {
            "predicted_class",
            "confidence",
            "is_malicious"
        }

        missing = required_columns - set(detections.columns)

        if missing:
            raise ValueError(
                f"Colonnes manquantes : {sorted(missing)}"
            )

        # Vérifier les flux originaux
        if flows is not None:

            if not isinstance(flows, pd.DataFrame):
                raise TypeError(
                    "Les flux doivent etre un DataFrame."
                )

            if len(flows) != len(detections):
                raise ValueError(
                    "Le nombre de flux ne correspond pas "
                    "au nombre de detections."
                )

        alerts = []

        for position in range(len(detections)):

            detection = detections.iloc[position]

            if not bool(detection["is_malicious"]):
                continue

            flow = None
            flow_index = None

            if flows is not None:
                flow = flows.iloc[position]
                flow_index = str(flows.index[position])

            alert = self.create_alert(
                detection=detection,
                flow=flow,
                flow_index=flow_index
            )

            if alert:
                alerts.append(alert)

        saved = self.save_alerts(alerts)

        print("\n========== ALERTES SOC ==========")
        print("Flux analyses :", len(detections))
        print("Alertes generees :", len(alerts))
        print("Alertes enregistrees :", saved)

        return alerts

    def get_alerts(self):

        if not ALERTS_FILE.exists():
            return []

        with open(ALERTS_FILE, "r", encoding="utf-8") as file:
            alerts = json.load(file)

        if not isinstance(alerts, list):
            raise ValueError("Format de l'historique invalide.")

        return alerts
