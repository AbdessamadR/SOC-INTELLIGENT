
"""
LLM Incident Report Generator
Analyse les incidents SOC avec un modèle Qwen local via Ollama.
Le LLM fournit une aide à l'analyse, pas une décision de sécurité.
"""

import json
import requests


class LLMReportGenerator:

    def __init__(
        self,
        model="qwen2.5:3b",
        base_url="http://localhost:11434",
        timeout=400
    ):
        self.model = model
        self.url = f"{base_url}/api/generate"
        self.timeout = timeout

    def _build_prompt(self, incident):

        mitre = incident.get("mitre", {})
        techniques = mitre.get("techniques", [])

        mitre_text = [
            f"{item.get('id')} - {item.get('name')}"
            for item in techniques
        ]

        context = {
            "attack_type": incident.get("attack_type"),
            "destination_port": incident.get("destination_port"),
            "alert_count": incident.get("alert_count"),
            "risk_score": incident.get("risk_score"),
            "risk_level": incident.get("risk_level"),
            "correlation_score": incident.get("correlation_score"),
            "mitre_tactics": mitre.get("tactics", []),
            "mitre_techniques": mitre_text,
            "mitre_confidence": mitre.get("confidence"),
            "limitations": [
                "Les adresses IP ne sont pas disponibles.",
                "Les timestamps sont des dates de création des alertes.",
                "La corrélation est comportementale et heuristique.",
                "Les techniques MITRE sont des hypothèses candidates."
            ]
        }

        return f"""
Tu es un analyste SOC senior qui rédige des rapports en français.

Analyse les informations suivantes :
{json.dumps(context, ensure_ascii=False, indent=2)}

Produis un rapport JSON valide avec exactement ces champs :
{{
  "executive_summary": "Résumé de l'incident",
  "technical_analysis": "Analyse technique",
  "mitre_analysis": "Interprétation des techniques candidates",
  "risk_interpretation": "Interprétation du niveau de risque",
  "recommendations": [
    "Recommandation 1",
    "Recommandation 2",
    "Recommandation 3"
  ],
  "limitations": [
    "Limitation importante"
  ],
  "analyst_verdict": "Conclusion prudente"
}}

Règles :
- N'invente aucune adresse IP, victime ou indicateur de compromission.
- Ne prétends pas qu'une technique MITRE est confirmée.
- Ne transforme pas le score de risque en probabilité.
- Ne propose aucune action destructive automatique.
- Distingue les observations des hypothèses.
- Réponds uniquement avec le JSON, sans Markdown.
"""

    def generate_report(self, incident):

        prompt = self._build_prompt(incident)

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {
                "temperature": 0.2,
                "num_predict": 1200
            }
        }

        try:
            response = requests.post(
                self.url,
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

            raw_output = response.json().get("response", "")
            report = json.loads(raw_output)

            return {
                "status": "SUCCESS",
                "model": self.model,
                "report": report
            }

        except requests.exceptions.Timeout:
            return {
                "status": "TIMEOUT",
                "model": self.model,
                "error": "Le modèle a dépassé le délai autorisé."
            }

        except requests.exceptions.RequestException as error:
            return {
                "status": "API_ERROR",
                "model": self.model,
                "error": str(error)
            }

        except (json.JSONDecodeError, TypeError):
            return {
                "status": "INVALID_OUTPUT",
                "model": self.model,
                "error": "La réponse du modèle n'est pas un JSON valide."
            }
