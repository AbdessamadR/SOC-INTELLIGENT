
class RiskScoringEngine:
    """
    Calcule un score de risque explicable pour chaque incident candidat.

    Score heuristique sur 100, et non une probabilité de compromission.
    Ne modifie jamais les incidents originaux.
    """

    SEVERITY_WEIGHTS = {
        "CRITICAL": 40,
        "HIGH": 30,
        "MEDIUM": 20,
        "LOW": 10,
        "INFO": 0,
    }

    ATTACK_WEIGHTS = {
        "DDoS": 25,
        "DoS": 23,
        "Web Attacks": 25,
        "Brute Force": 20,
        "Bots": 18,
        "Port Scanning": 12,
    }

    def __init__(self):
        self.max_alert_points = 15

    @staticmethod
    def _clamp(value, minimum=0, maximum=100):
        return max(minimum, min(maximum, value))

    @staticmethod
    def _risk_level(score):
        if score >= 80:
            return "CRITICAL"
        if score >= 60:
            return "HIGH"
        if score >= 35:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _severity_from_attack(attack_type):
        if attack_type in ("DDoS", "Web Attacks"):
            return "CRITICAL"
        if attack_type in ("DoS", "Brute Force", "Bots"):
            return "HIGH"
        if attack_type == "Port Scanning":
            return "MEDIUM"
        return "LOW"

    def score_incident(self, incident):
        """
        Calcule le score d'un incident candidat.
        Les pondérations sont explicites et modifiables.
        """

        attack_type = incident.get("attack_type", "Unknown")
        alert_count = max(0, int(incident.get("alert_count", 0)))

        correlation = self._clamp(
            float(incident.get("correlation_score", 0))
        )

        severity = self._severity_from_attack(attack_type)

        # 1. Gravité intrinsèque de l'attaque : 40 points maximum.
        severity_points = (
            self.SEVERITY_WEIGHTS.get(severity, 10)
        )

        # 2. Type d'attaque : 25 points maximum.
        attack_points = self.ATTACK_WEIGHTS.get(attack_type, 5)

        # 3. Volume d'alertes : 15 points maximum.
        alert_points = min(
            self.max_alert_points,
            alert_count * 1.5
        )

        # 4. Similarité comportementale : 20 points maximum.
        correlation_points = correlation * 0.20

        total = self._clamp(
            severity_points
            + attack_points
            + alert_points
            + correlation_points
        )

        score = round(total, 2)
        level = self._risk_level(score)

        return {
            **incident,
            "risk_score": score,
            "risk_level": level,
            "risk_breakdown": {
                "severity": severity_points,
                "attack_type": attack_points,
                "alert_volume": round(alert_points, 2),
                "correlation": round(correlation_points, 2),
            },
            "risk_explanation": (
                f"Risque {level} : attaque {attack_type}, "
                f"{alert_count} alertes, "
                f"similarité comportementale de {correlation}%."
            )
        }

    def score_incidents(self, incidents):
        """
        Classe les incidents du risque le plus élevé au plus faible.
        Retourne une nouvelle liste sans modifier l'entrée.
        """

        scored = [
            self.score_incident(incident)
            for incident in incidents
        ]

        scored.sort(
            key=lambda item: item["risk_score"],
            reverse=True
        )

        for rank, incident in enumerate(scored, start=1):
            incident["priority_rank"] = rank

        from collections import Counter

        return {
            "incidents": scored,
            "total_incidents": len(scored),
            "risk_distribution": dict(
                Counter(x["risk_level"] for x in scored)
            ),
            "average_risk_score": (
                round(
                    sum(x["risk_score"] for x in scored)
                    / len(scored),
                    2
                )
                if scored else 0
            ),
            "method": "Explainable Rule-Based Risk Scoring",
            "limitations": [
                "Score heuristique et non probabilité de compromission.",
                "La sévérité est définie par des règles prédéfinies.",
                "Le volume dépend du jeu de données analysé.",
                "La décision finale reste celle de l'analyste SOC."
            ]
        }
