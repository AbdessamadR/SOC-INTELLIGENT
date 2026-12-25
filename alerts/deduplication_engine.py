
import hashlib
import json
from datetime import datetime, timezone


class DeduplicationEngine:
    """
    Regroupe les alertes ayant exactement le même contexte réseau
    dans une fenêtre temporelle configurable.

    Les alertes originales ne sont jamais supprimées ni modifiées.
    """

    def __init__(self, window_seconds=300):
        if window_seconds <= 0:
            raise ValueError("window_seconds doit etre positif.")

        self.window_seconds = window_seconds

    @staticmethod
    def _parse_timestamp(value):
        if not value:
            return None

        try:
            timestamp = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )

            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)

            return timestamp

        except (ValueError, TypeError, AttributeError):
            return None

    @staticmethod
    def _fingerprint(alert):
        context = alert.get("flow_context")

        # Sans contexte réseau, pas de fusion automatique.
        if not isinstance(context, dict) or not context:
            return None

        signature = {
            "attack_type": alert.get("attack_type"),
            "flow_context": context
        }

        serialized = json.dumps(
            signature,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def deduplicate(self, alerts):
        if not isinstance(alerts, list):
            raise TypeError("alerts doit etre une liste.")

        groups = []
        active_groups = {}

        for alert in alerts:

            if not isinstance(alert, dict):
                raise TypeError("Chaque alerte doit etre un dictionnaire.")

            fingerprint = self._fingerprint(alert)
            timestamp = self._parse_timestamp(
                alert.get("timestamp")
            )

            # Conserver séparément les alertes sans contexte
            # ou dont la date est invalide.
            if fingerprint is None or timestamp is None:
                groups.append({
                    "representative": alert,
                    "occurrences": [alert],
                    "duplicate_count": 0
                })
                continue

            matching_group = active_groups.get(fingerprint)

            if matching_group is not None:
                last_timestamp = matching_group["_last_timestamp"]

                elapsed = (
                    timestamp - last_timestamp
                ).total_seconds()

                if 0 <= elapsed <= self.window_seconds:
                    matching_group["occurrences"].append(alert)
                    matching_group["duplicate_count"] += 1
                    matching_group["_last_timestamp"] = timestamp
                    continue

            group = {
                "representative": alert,
                "occurrences": [alert],
                "duplicate_count": 0,
                "_last_timestamp": timestamp
            }

            groups.append(group)
            active_groups[fingerprint] = group

        # Nettoyer les champs internes
        public_groups = []

        for group in groups:
            public_groups.append({
                "representative": group["representative"],
                "occurrences": group["occurrences"],
                "duplicate_count": group["duplicate_count"]
            })

        unique_alerts = [
            group["representative"]
            for group in public_groups
        ]

        duplicates_count = sum(
            group["duplicate_count"]
            for group in public_groups
        )

        return {
            "unique_alerts": unique_alerts,
            "duplicate_groups": [
                group
                for group in public_groups
                if group["duplicate_count"] > 0
            ],
            "total_alerts": len(alerts),
            "unique_count": len(unique_alerts),
            "duplicates_count": duplicates_count
        }
