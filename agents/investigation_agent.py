
from datetime import datetime, timezone


class InvestigationAgent:

    def __init__(self):
        self.agent_name = "SOC Investigation Agent"

        self.attack_knowledge = {
            "DoS": {
                "risk": "Denial of Service",
                "impact": "Indisponibilite ou degradation d'un service.",
                "investigation": [
                    "Examiner le volume de trafic entrant.",
                    "Analyser les taux de paquets et les durees des flux.",
                    "Identifier les services potentiellement affectes."
                ],
                "recommendations": [
                    "Mettre en place une limitation du trafic.",
                    "Surveiller la disponibilite du service.",
                    "Examiner les sources des flux suspects."
                ]
            },
            "DDoS": {
                "risk": "Distributed Denial of Service",
                "impact": "Saturation potentielle des ressources reseau ou serveur.",
                "investigation": [
                    "Examiner les volumes de trafic.",
                    "Rechercher plusieurs sources de trafic suspectes.",
                    "Controler la disponibilite des services."
                ],
                "recommendations": [
                    "Activer les protections anti-DDoS disponibles.",
                    "Appliquer des regles de filtrage adaptees.",
                    "Surveiller les ressources reseau."
                ]
            },
            "Brute Force": {
                "risk": "Tentatives repetees d'authentification",
                "impact": "Compromission potentielle d'un compte.",
                "investigation": [
                    "Examiner les connexions echouees.",
                    "Identifier les services d'authentification concernes.",
                    "Rechercher des tentatives repetitives."
                ],
                "recommendations": [
                    "Renforcer les politiques de mots de passe.",
                    "Activer l'authentification multifacteur.",
                    "Appliquer une limitation des tentatives."
                ]
            },
            "Port Scanning": {
                "risk": "Reconnaissance reseau",
                "impact": "Identification potentielle des services exposes.",
                "investigation": [
                    "Examiner les ports sollicites.",
                    "Analyser la frequence des connexions.",
                    "Identifier les services concernes."
                ],
                "recommendations": [
                    "Verifier les ports exposes.",
                    "Fermer les services non necessaires.",
                    "Renforcer les regles du pare-feu."
                ]
            },
            "Bots": {
                "risk": "Activite potentielle de bot",
                "impact": "Automatisation possible d'activites malveillantes.",
                "investigation": [
                    "Examiner la repetitivite des flux.",
                    "Analyser les caracteristiques du trafic.",
                    "Rechercher des communications inhabituelles."
                ],
                "recommendations": [
                    "Examiner les equipements concernes.",
                    "Controler les communications suspectes.",
                    "Rechercher les signes d'une compromission."
                ]
            },
            "Web Attacks": {
                "risk": "Activite Web potentiellement malveillante",
                "impact": "Compromission possible d'une application Web.",
                "investigation": [
                    "Examiner les requetes Web suspectes.",
                    "Analyser les journaux du serveur Web.",
                    "Identifier les applications concernees."
                ],
                "recommendations": [
                    "Verifier les journaux applicatifs.",
                    "Renforcer les protections de l'application.",
                    "Corriger les vulnerabilites identifiees."
                ]
            }
        }

        print("Investigation Agent initialise.")

    def investigate(self, alert):

        required = [
            "alert_id",
            "attack_type",
            "severity",
            "confidence",
            "timestamp"
        ]

        missing = [field for field in required if field not in alert]

        if missing:
            raise ValueError(f"Informations manquantes : {missing}")

        attack_type = alert["attack_type"]

        if attack_type == "Normal Traffic":
            raise ValueError("Une alerte normale ne necessite pas d'investigation.")

        knowledge = self.attack_knowledge.get(attack_type)

        if knowledge is None:
            raise ValueError(f"Type d'attaque inconnu : {attack_type}")

        confidence = float(alert["confidence"])

        if not 0 <= confidence <= 1:
            raise ValueError("Confiance invalide.")

        return {
            "report_id": f"INV-{alert['alert_id']}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "agent": self.agent_name,
            "alert_id": alert["alert_id"],
            "attack_type": attack_type,
            "severity": alert["severity"],
            "confidence": confidence,
            "risk": knowledge["risk"],
            "potential_impact": knowledge["impact"],
            "investigation_steps": knowledge["investigation"],
            "recommendations": knowledge["recommendations"],
            "conclusion": (
                f"Le modele ML a detecte une activite "
                f"correspondant a la categorie {attack_type}. "
                "Une verification par un analyste est necessaire."
            ),
            "status": "PENDING_ANALYST_REVIEW"
        }
