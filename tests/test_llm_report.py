
from alerts.alert_manager import AlertManager
from alerts.deduplication_engine import DeduplicationEngine
from alerts.incident_correlation_engine import IncidentCorrelationEngine
from alerts.risk_scoring_engine import RiskScoringEngine
from intelligence.mitre_mapper import MitreMapper
from llm.report_generator import LLMReportGenerator


print("1. Chargement des alertes...")
alerts = AlertManager().get_alerts()

print("2. Déduplication...")
dedup = DeduplicationEngine(window_seconds=300)
dedup_result = dedup.deduplicate(alerts)

print("3. Corrélation...")
correlation = IncidentCorrelationEngine().correlate(
    dedup_result["unique_alerts"]
)

print("4. Risk scoring...")
scoring = RiskScoringEngine().score_incidents(
    correlation["incidents"]
)

incidents = scoring["incidents"]

if not incidents:
    raise RuntimeError("Aucun incident disponible pour le test.")

# Sélection du premier incident classé par risque
incident = incidents[0]

print("\nINCIDENT SELECTIONNE")
print("ID :", incident.get("incident_id"))
print("TYPE :", incident.get("attack_type"))
print("RISQUE :", incident.get("risk_level"))
print("SCORE :", incident.get("risk_score"))

print("\n5. Enrichissement MITRE...")
incident = MitreMapper().enrich_incident(incident)

print("MITRE :", incident["mitre"]["techniques"])

print("\n6. Génération du rapport Qwen2...")
generator = LLMReportGenerator()
result = generator.generate_report(incident)

print("\n========== RESULTAT LLM ==========")
print("STATUT :", result["status"])

if result["status"] == "SUCCESS":
    for key, value in result["report"].items():
        print(f"\n{key.upper()} :")
        print(value)
else:
    print("ERREUR :", result.get("error"))
