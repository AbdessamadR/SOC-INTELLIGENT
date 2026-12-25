
"""
MITRE ATT&CK Mapper
Associe les catégories CICIDS2017 à des techniques ATT&CK candidates.
Ces associations sont indicatives et doivent être confirmées par un analyste.
"""

MITRE_MAPPING = {
    "DDoS": {
        "tactics": ["Impact"],
        "techniques": [
            {
                "id": "T1498",
                "name": "Network Denial of Service",
                "description": "Saturation des ressources réseau pour perturber un service."
            }
        ],
        "confidence": "medium"
    },
    "DoS": {
        "tactics": ["Impact"],
        "techniques": [
            {
                "id": "T1499",
                "name": "Endpoint Denial of Service",
                "description": "Perturbation de la disponibilité d'un service ou d'un endpoint."
            }
        ],
        "confidence": "medium"
    },
    "Brute Force": {
        "tactics": ["Credential Access"],
        "techniques": [
            {
                "id": "T1110",
                "name": "Brute Force",
                "description": "Tentatives répétées visant à découvrir des identifiants."
            }
        ],
        "confidence": "high"
    },
    "Port Scanning": {
        "tactics": ["Reconnaissance"],
        "techniques": [
            {
                "id": "T1046",
                "name": "Network Service Discovery",
                "description": "Identification des services accessibles sur un réseau."
            }
        ],
        "confidence": "medium"
    },
    "Web Attacks": {
        "tactics": ["Initial Access", "Execution"],
        "techniques": [
            {
                "id": "T1190",
                "name": "Exploit Public-Facing Application",
                "description": "Exploitation potentielle d'une application accessible depuis Internet."
            }
        ],
        "confidence": "low"
    },
    "Bots": {
        "tactics": ["Command and Control"],
        "techniques": [
            {
                "id": "T1071",
                "name": "Application Layer Protocol",
                "description": "Utilisation de protocoles applicatifs pour communiquer."
            }
        ],
        "confidence": "low"
    }
}


class MitreMapper:

    def map_attack(self, attack_type):
        """Retourne les techniques candidates pour une catégorie d'attaque."""

        mapping = MITRE_MAPPING.get(attack_type)

        if mapping is None:
            return {
                "attack_type": attack_type,
                "tactics": [],
                "techniques": [],
                "confidence": "unknown",
                "status": "NO_MAPPING"
            }

        return {
            "attack_type": attack_type,
            "tactics": mapping["tactics"].copy(),
            "techniques": [technique.copy() for technique in mapping["techniques"]],
            "confidence": mapping["confidence"],
            "status": "MAPPED"
        }

    def enrich_incident(self, incident):
        """Ajoute le contexte MITRE sans modifier l'incident original."""

        enriched = incident.copy()
        enriched["mitre"] = self.map_attack(
            incident.get("attack_type", "Unknown")
        )

        return enriched

    def enrich_incidents(self, incidents):
        """Enrichit une liste d'incidents."""

        return [
            self.enrich_incident(incident)
            for incident in incidents
        ]
