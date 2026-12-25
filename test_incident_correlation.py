
from alerts.alert_manager import AlertManager
from alerts.deduplication_engine import DeduplicationEngine
from alerts.incident_correlation_engine import IncidentCorrelationEngine

# 1. Charger les alertes sans modifier le fichier JSON
alerts = AlertManager().get_alerts()

# 2. Supprimer les doublons en mémoire
dedup_result = DeduplicationEngine(
    window_seconds=300
).deduplicate(alerts)

unique_alerts = dedup_result["unique_alerts"]

# 3. Corréler uniquement les alertes uniques
engine = IncidentCorrelationEngine(
    eps=2.5,
    min_samples=2
)

result = engine.correlate(unique_alerts)

# 4. Afficher les résultats
print("\n========== INCIDENT CORRELATION ==========")
print("Alertes avec contexte :", result["total_alerts_with_context"])
print("Alertes corrélées :", result["correlated_alerts"])
print("Alertes non corrélées :", result["uncorrelated_alerts"])
print("Incidents candidats :", result["incident_count"])

print("\n========== INCIDENTS DETECTES ==========")

for incident in result["incidents"][:20]:
    print("\nID :", incident["incident_id"])
    print("Type :", incident["attack_type"])
    print("Port :", incident["destination_port"])
    print("Nombre d'alertes :", incident["alert_count"])
    print("Score de similarité :", incident["correlation_score"])
    print("Distance moyenne :", incident["mean_behavior_distance"])
    print("Justification :", incident["rationale"])

print("\n========== LIMITATIONS ==========")
for limitation in result["limitations"]:
    print("-", limitation)
