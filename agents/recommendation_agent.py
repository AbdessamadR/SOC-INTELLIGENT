
from datetime import datetime, timezone
import uuid


class RecommendationAgent:
    """
    Agent de recommandations de sécurité.
    Produit des actions priorisées à partir d'un rapport
    généré par l'InvestigationAgent.
    """

    KNOWLEDGE_BASE = {
        "DDoS": [
            {
                "priority": "CRITICAL",
                "category": "NETWORK",
                "action": "Activer les mécanismes de protection anti-DDoS.",
                "reason": "Réduire l'impact potentiel d'un trafic distribué."
            },
            {
                "priority": "HIGH",
                "category": "NETWORK",
                "action": "Analyser les volumes et les sources du trafic entrant.",
                "reason": "Identifier les flux anormaux."
            },
            {
                "priority": "HIGH",
                "category": "INFRASTRUCTURE",
                "action": "Vérifier la capacité des serveurs et des équipements réseau.",
                "reason": "Prévenir une saturation des ressources."
            }
        ],

        "DoS": [
            {
                "priority": "HIGH",
                "category": "NETWORK",
                "action": "Examiner les connexions et les volumes de trafic.",
                "reason": "Identifier les flux responsables de la saturation."
            },
            {
                "priority": "HIGH",
                "category": "NETWORK",
                "action": "Vérifier les règles de filtrage du pare-feu.",
                "reason": "Limiter les connexions potentiellement malveillantes."
            },
            {
                "priority": "MEDIUM",
                "category": "INFRASTRUCTURE",
                "action": "Surveiller la disponibilité des services.",
                "reason": "Détecter une éventuelle dégradation."
            }
        ],

        "Brute Force": [
            {
                "priority": "HIGH",
                "category": "AUTHENTICATION",
                "action": "Vérifier les tentatives de connexion échouées.",
                "reason": "Identifier les comptes ciblés."
            },
            {
                "priority": "HIGH",
                "category": "AUTHENTICATION",
                "action": "Activer ou renforcer la limitation des tentatives de connexion.",
                "reason": "Réduire les tentatives répétées."
            },
            {
                "priority": "MEDIUM",
                "category": "AUTHENTICATION",
                "action": "Vérifier l'activation de l'authentification multifacteur.",
                "reason": "Renforcer la protection des comptes."
            }
        ],

        "Port Scanning": [
            {
                "priority": "MEDIUM",
                "category": "NETWORK",
                "action": "Identifier les ports et services ciblés.",
                "reason": "Déterminer la surface d'exposition."
            },
            {
                "priority": "MEDIUM",
                "category": "NETWORK",
                "action": "Vérifier les ports ouverts non nécessaires.",
                "reason": "Réduire la surface d'attaque."
            },
            {
                "priority": "LOW",
                "category": "MONITORING",
                "action": "Surveiller les nouvelles tentatives de balayage.",
                "reason": "Détecter une éventuelle reconnaissance répétée."
            }
        ],

        "Bots": [
            {
                "priority": "HIGH",
                "category": "NETWORK",
                "action": "Analyser les communications réseau associées.",
                "reason": "Identifier les comportements automatisés suspects."
            },
            {
                "priority": "HIGH",
                "category": "ENDPOINT",
                "action": "Vérifier les machines concernées avec les outils de sécurité.",
                "reason": "Rechercher une éventuelle compromission."
            },
            {
                "priority": "MEDIUM",
                "category": "MONITORING",
                "action": "Rechercher des communications répétitives ou inhabituelles.",
                "reason": "Identifier les comportements persistants."
            }
        ],

        "Web Attacks": [
            {
                "priority": "CRITICAL",
                "category": "WEB_SECURITY",
                "action": "Examiner les requêtes HTTP suspectes et les journaux applicatifs.",
                "reason": "Identifier les requêtes potentiellement malveillantes."
            },
            {
                "priority": "HIGH",
                "category": "WEB_SECURITY",
                "action": "Vérifier les règles du pare-feu applicatif WAF.",
                "reason": "Renforcer la protection de l'application."
            },
            {
                "priority": "HIGH",
                "category": "APPLICATION",
                "action": "Vérifier les vulnérabilités de l'application concernée.",
                "reason": "Identifier les éventuelles faiblesses exploitables."
            }
        ]
    }

    PRIORITY_ORDER = {
        "CRITICAL": 1,
        "HIGH": 2,
        "MEDIUM": 3,
        "LOW": 4
    }

    def __init__(self):
        print("Recommendation Agent initialise.")

    def validate_report(self, report):
        if not isinstance(report, dict):
            raise TypeError("Le rapport doit etre un dictionnaire.")

        required_fields = [
            "alert_id",
            "attack_type",
            "severity",
            "confidence"
        ]

        missing = [
            field for field in required_fields
            if field not in report
        ]

        if missing:
            raise ValueError(
                f"Champs manquants dans le rapport : {missing}"
            )

        attack_type = report["attack_type"]

        if attack_type not in self.KNOWLEDGE_BASE:
            raise ValueError(
                f"Type d'attaque non pris en charge : {attack_type}"
            )

        confidence = float(report["confidence"])

        if not 0 <= confidence <= 1:
            raise ValueError("La confiance doit etre comprise entre 0 et 1.")

    def generate_recommendations(self, investigation_report):
        self.validate_report(investigation_report)

        attack_type = investigation_report["attack_type"]

        recommendations = []

        for item in self.KNOWLEDGE_BASE[attack_type]:
            recommendations.append({
                "recommendation_id": str(uuid.uuid4()),
                "priority": item["priority"],
                "category": item["category"],
                "action": item["action"],
                "reason": item["reason"],
                "status": "PENDING_ANALYST_APPROVAL"
            })

        recommendations.sort(
            key=lambda item: self.PRIORITY_ORDER[item["priority"]]
        )

        return {
            "report_id": "REC-" + str(uuid.uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "agent": "SOC Recommendation Agent",
            "alert_id": investigation_report["alert_id"],
            "attack_type": attack_type,
            "severity": investigation_report["severity"],
            "confidence": float(investigation_report["confidence"]),
            "total_recommendations": len(recommendations),
            "recommendations": recommendations,
            "status": "PENDING_ANALYST_REVIEW"
        }

    def display_report(self, recommendation_report):
        print("\n========== RECOMMENDATION REPORT ==========")
        print("Attack type :", recommendation_report["attack_type"])
        print("Severity :", recommendation_report["severity"])
        print("Confidence :", recommendation_report["confidence"])
        print("Recommendations :",
              recommendation_report["total_recommendations"])

        for index, recommendation in enumerate(
            recommendation_report["recommendations"], start=1
        ):
            print(f"\n--- Recommendation {index} ---")
            print("Priority :", recommendation["priority"])
            print("Category :", recommendation["category"])
            print("Action :", recommendation["action"])
            print("Reason :", recommendation["reason"])
            print("Status :", recommendation["status"])

        print("\nStatus :", recommendation_report["status"])
        print("===========================================")
