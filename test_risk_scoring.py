
from alerts.alert_manager import AlertManager
from alerts.deduplication_engine import DeduplicationEngine
from alerts.incident_correlation_engine import IncidentCorrelationEngine
from alerts.risk_scoring_engine import RiskScoringEngine


# 1. Charger les alertes
alerts = AlertManager().get_alerts()

# 2. Déduplication
dedup = DeduplicationEngine(window_seconds=300)
dedup_result = dedup.deduplicate(alerts)

# 3. Corrélation
correlation = IncidentCorrelationEngine()
correlation_result = correlation.correlate(
    dedup_result["unique_alerts"]
)

# 4. Risk scoring
scoring = RiskScoringEngine()
risk_result = scoring.score_incidents(
    correlation_result["incidents"]
)

print("\n========== RISK SCORING ==========")
print("Incidents analysés :", risk_result["total_incidents"])
print("Score moyen :", risk_result["average_risk_score"])
print("Distribution :", risk_result["risk_distribution"])

print("\n========== TOP INCIDENTS ==========")

for incident in risk_result["incidents"][:10]:
    print("\nPriorité :", incident["priority_rank"])
    print("ID :", incident["incident_id"])
    print("Type :", incident["attack_type"])
    print("Alertes :", incident["alert_count"])
    print("Score :", incident["risk_score"])
    print("Niveau :", incident["risk_level"])
    print("Détail :", incident["risk_breakdown"])
    print("Explication :", incident["risk_explanation"])
