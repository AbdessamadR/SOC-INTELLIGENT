
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from uuid import uuid4

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import RobustScaler


class IncidentCorrelationEngine:
    """
    Regroupe des alertes en incidents candidats à partir
    de la similarité comportementale des flux CICIDS2017.

    Important :
    - Ne modifie jamais les alertes originales.
    - Ne prétend pas identifier des connexions réseau réelles.
    - Les timestamps sont ceux de création des alertes.
    """

    FEATURES = [
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Flow Bytes/s",
        "Flow Packets/s",
        "Flow IAT Mean",
        "Fwd IAT Mean",
        "Bwd IAT Mean",
        "SYN Flag Count",
        "ACK Flag Count",
    ]

    def __init__(self, eps=2.5, min_samples=2):
        self.eps = eps
        self.min_samples = min_samples

    @staticmethod
    def _parse_timestamp(value):
        try:
            return datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return None

    def _prepare_alerts(self, alerts):
        groups = defaultdict(list)

        for alert in alerts:
            context = alert.get("flow_context")

            if not isinstance(context, dict) or not context:
                continue

            attack_type = alert.get("attack_type")
            port = context.get("Destination Port")

            if attack_type is None or port is None:
                continue

            try:
                port = float(port)
                if not np.isfinite(port):
                    continue
            except (TypeError, ValueError):
                continue

            # La clé empêche de mélanger les types d'attaque.
            groups[(attack_type, port)].append(alert)

        return groups

    def _build_matrix(self, alerts):
        matrix = []

        for alert in alerts:
            context = alert["flow_context"]
            row = []

            for feature in self.FEATURES:
                value = context.get(feature, 0)

                try:
                    value = float(value)
                    if not np.isfinite(value):
                        value = 0.0
                except (TypeError, ValueError):
                    value = 0.0

                # Les caractéristiques CICIDS ont des échelles
                # très différentes : transformation logarithmique.
                row.append(np.log1p(abs(value)))

            matrix.append(row)

        return np.asarray(matrix, dtype=float)

    def _cluster_group(self, alerts, attack_type, port):
        if len(alerts) < self.min_samples:
            return []

        matrix = self._build_matrix(alerts)

        # Normalisation robuste pour limiter l'effet des valeurs extrêmes.
        scaled = RobustScaler().fit_transform(matrix)

        model = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric="euclidean"
        )

        labels = model.fit_predict(scaled)

        incidents = []

        for label in sorted(set(labels)):
            if label == -1:
                continue

            members = [
                alerts[i]
                for i, cluster_label in enumerate(labels)
                if cluster_label == label
            ]

            if len(members) < 2:
                continue

            indices = [
                i for i, cluster_label in enumerate(labels)
                if cluster_label == label
            ]

            distances = []

            for i, j in combinations(indices, 2):
                distances.append(
                    float(np.linalg.norm(scaled[i] - scaled[j]))
                )

            mean_distance = (
                float(np.mean(distances)) if distances else 0.0
            )

            # Indice heuristique de similarité, pas une probabilité.
            similarity_score = max(
                0.0,
                min(100.0, 100 * (1 - mean_distance / (2 * self.eps)))
            )

            timestamps = [
                self._parse_timestamp(a.get("timestamp"))
                for a in members
            ]
            timestamps = [t for t in timestamps if t is not None]

            incidents.append({
                "incident_id": f"INC-{uuid4().hex[:8].upper()}",
                "attack_type": attack_type,
                "destination_port": port,
                "alert_count": len(members),
                "alert_ids": [
                    a.get("alert_id") for a in members
                ],
                "first_alert_created": (
                    min(timestamps).isoformat() if timestamps else None
                ),
                "last_alert_created": (
                    max(timestamps).isoformat() if timestamps else None
                ),
                "correlation_score": round(similarity_score, 2),
                "mean_behavior_distance": round(mean_distance, 4),
                "method": "DBSCAN",
                "rationale": (
                    f"{len(members)} alertes de type {attack_type}, "
                    f"port destination {port}, regroupées selon "
                    "la proximité de leurs caractéristiques de flux."
                )
            })

        return incidents

    def correlate(self, alerts):
        """
        Entrée : alertes uniques issues de la déduplication.
        Sortie : incidents candidats et statistiques.
        """

        groups = self._prepare_alerts(alerts)
        incidents = []

        for (attack_type, port), group_alerts in groups.items():
            incidents.extend(
                self._cluster_group(group_alerts, attack_type, port)
            )

        incidents.sort(
            key=lambda x: (
                x["attack_type"],
                x["destination_port"],
                x["incident_id"]
            )
        )

        correlated_alert_ids = {
            alert_id
            for incident in incidents
            for alert_id in incident["alert_ids"]
        }

        total_with_context = sum(len(group) for group in groups.values())

        return {
            "incidents": incidents,
            "total_alerts_with_context": total_with_context,
            "correlated_alerts": len(correlated_alert_ids),
            "uncorrelated_alerts": (
                total_with_context - len(correlated_alert_ids)
            ),
            "incident_count": len(incidents),
            "method": "DBSCAN",
            "limitations": [
                "Absence des adresses IP et des identifiants de flux.",
                "Les timestamps représentent la création des alertes.",
                "Les incidents sont des regroupements comportementaux candidats.",
                "Le score de corrélation est un indice heuristique, pas une probabilité."
            ]
        }
