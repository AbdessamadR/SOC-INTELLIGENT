import sys
import json
from pathlib import Path

import pandas as pd
import streamlit as st

# ============================================================
# 1. CONFIGURATION ET IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml_engine.detection_engine import DetectionEngine
from alerts.alert_manager import AlertManager
from alerts.deduplication_engine import DeduplicationEngine
from alerts.incident_correlation_engine import IncidentCorrelationEngine
from alerts.risk_scoring_engine import RiskScoringEngine
from llm.report_generator import LLMReportGenerator


st.set_page_config(
    page_title="SOC-INTELLIGENT",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ SOC-INTELLIGENT")
st.subheader("Intelligent Security Operations Center")
st.caption(
    "Détection, corrélation, priorisation et investigation "
    "des cyberattaques avec Machine Learning et IA générative."
)

st.divider()


# ============================================================
# 2. CONSTANTES
# ============================================================

# Clés de session à invalider lors d'une nouvelle analyse
KEYS_TO_RESET = [
    "dedup_result",
    "correlation_result",
    "risk_scoring_result",
    "scored_incidents",
    "llm_report_result",
    "llm_report_incident_index",
]

POSSIBLE_LABEL_COLUMNS = [
    "Classe",
    "class",
    "label",
    "prediction",
    "predicted_class",
]


def reset_analysis_state():
    """Supprime les résultats des analyses précédentes."""
    for key in KEYS_TO_RESET:
        st.session_state.pop(key, None)


# ============================================================
# 3. MAPPING MITRE ATT&CK
# ============================================================

MITRE_CANDIDATES = {
    "DDoS": {
        "tactics": ["Impact"],
        "techniques": [
            {"id": "T1498", "name": "Network Denial of Service"}
        ],
        "confidence": "medium"
    },
    "DoS": {
        "tactics": ["Impact"],
        "techniques": [
            {"id": "T1499", "name": "Endpoint Denial of Service"}
        ],
        "confidence": "medium"
    },
    "Brute Force": {
        "tactics": ["Credential Access"],
        "techniques": [
            {"id": "T1110", "name": "Brute Force"}
        ],
        "confidence": "high"
    },
    "Port Scanning": {
        "tactics": ["Reconnaissance"],
        "techniques": [
            {"id": "T1046", "name": "Network Service Discovery"}
        ],
        "confidence": "medium"
    },
    "Web Attacks": {
        "tactics": ["Initial Access", "Execution"],
        "techniques": [
            {
                "id": "T1190",
                "name": "Exploit Public-Facing Application"
            }
        ],
        "confidence": "low"
    },
    "Bots": {
        "tactics": ["Command and Control"],
        "techniques": [
            {
                "id": "T1071",
                "name": "Application Layer Protocol"
            }
        ],
        "confidence": "low"
    }
}


def enrich_with_mitre(incident):
    """
    Ajoute les correspondances MITRE candidates
    sans modifier l'incident original.
    """
    enriched = incident.copy()
    attack_type = enriched.get("attack_type", "Unknown")

    enriched["mitre"] = MITRE_CANDIDATES.get(
        attack_type,
        {
            "tactics": [],
            "techniques": [],
            "confidence": "unknown"
        }
    )

    return enriched


# ============================================================
# 4. INITIALISATION DES COMPOSANTS
# ============================================================

@st.cache_resource
def load_components():
    engine = DetectionEngine()
    manager = AlertManager()
    deduplicator = DeduplicationEngine(window_seconds=300)
    correlator = IncidentCorrelationEngine()
    risk_scorer = RiskScoringEngine()

    llm_generator = LLMReportGenerator(
        model="qwen2.5:3b",
        base_url="http://localhost:11434",
        timeout=400
    )

    return (
        engine,
        manager,
        deduplicator,
        correlator,
        risk_scorer,
        llm_generator
    )


try:
    (
        engine,
        manager,
        deduplicator,
        correlator,
        risk_scorer,
        llm_generator
    ) = load_components()

    st.success(
        "Composants SOC initialisés : "
        "LightGBM, Alert Manager, DBSCAN, Risk Scoring et Qwen."
    )

except Exception as e:
    st.error(f"Erreur d'initialisation des composants : {e}")
    st.stop()


# ============================================================
# 5. SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Importer un fichier CSV",
    type=["csv"]
)

sample_mode = st.sidebar.checkbox(
    "Utiliser les données de test du projet",
    value=True
)

max_rows = st.sidebar.number_input(
    "Nombre maximum de flux",
    min_value=10,
    max_value=100000,
    value=10,
    step=10
)

st.sidebar.divider()
st.sidebar.markdown("### Modules actifs")
st.sidebar.write("🟢 LightGBM")
st.sidebar.write("🟢 Alert Manager")
st.sidebar.write("🟢 Déduplication")
st.sidebar.write("🟢 DBSCAN")
st.sidebar.write("🟢 Risk Scoring")
st.sidebar.write("🟢 MITRE ATT&CK")
st.sidebar.write("🟢 Qwen2.5:3B")


# ============================================================
# 6. CHARGEMENT DES DONNEES
# ============================================================

df = None

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("Fichier chargé.")
    except Exception as e:
        st.error(f"Erreur de lecture du CSV : {e}")
        st.stop()

elif sample_mode:
    sample_path = ROOT / "data" / "processed" / "X_test.csv"

    if sample_path.exists():
        df = pd.read_csv(sample_path, nrows=int(max_rows))
    else:
        st.warning("Fichier X_test.csv introuvable.")
        st.stop()

else:
    st.info("Importez un fichier CSV pour commencer.")
    st.stop()


if df is None or df.empty:
    st.warning("Aucune donnée disponible.")
    st.stop()

df = df.head(int(max_rows)).copy()


# ============================================================
# 7. APERCU DES DONNEES
# ============================================================

st.header("1. Données réseau")

col1, col2, col3 = st.columns(3)
col1.metric("Flux chargés", f"{len(df):,}")
col2.metric("Caractéristiques", len(df.columns))
col3.metric("Source", "CSV")

with st.expander("Afficher les données réseau"):
    st.dataframe(df.head(20), use_container_width=True)


# ============================================================
# 8. DETECTION LIGHTGBM
# ============================================================

st.divider()
st.header("2. Détection des cyberattaques")

if st.button("🚀 Lancer la détection", type="primary"):

    with st.spinner("Analyse du trafic réseau avec LightGBM..."):
        try:
            flows = df.reset_index(drop=True)
            detections = engine.predict(flows)

            alerts = manager.process_detections(
                detections,
                flows=flows
            )

            st.session_state["detections"] = pd.DataFrame(detections)
            st.session_state["alerts"] = pd.DataFrame(alerts)
            st.session_state["total_flows"] = len(flows)

            # Une nouvelle détection invalide les analyses précédentes
            reset_analysis_state()

            st.success("Détection terminée avec succès.")

        except Exception as e:
            st.error(f"Erreur pendant la détection : {e}")


# ============================================================
# 9. RESULTATS DE DETECTION
# ============================================================

if "detections" in st.session_state:

    results = st.session_state["detections"]
    alerts = st.session_state["alerts"]

    st.divider()
    st.header("3. Résultats de détection")

    c1, c2, c3 = st.columns(3)
    c1.metric("Flux analysés", f"{st.session_state['total_flows']:,}")
    c2.metric("Prédictions", f"{len(results):,}")
    c3.metric("Alertes générées", f"{len(alerts):,}")

    st.subheader("Prédictions du modèle")
    st.dataframe(results.head(100), use_container_width=True)

    label_column = next(
        (col for col in POSSIBLE_LABEL_COLUMNS if col in results.columns),
        None
    )

    if label_column:
        st.subheader("Répartition des catégories")
        st.bar_chart(results[label_column].value_counts())

    st.divider()
    st.header("4. Gestion des alertes")

    if not alerts.empty:
        st.dataframe(alerts, use_container_width=True)

        st.download_button(
            "📥 Télécharger les alertes",
            data=alerts.to_csv(index=False).encode("utf-8"),
            file_name="soc_alerts.csv",
            mime="text/csv"
        )
    else:
        st.info("Aucune alerte disponible dans le résultat retourné.")


# ============================================================
# 10. DEDUPLICATION, CORRELATION ET SCORING
# ============================================================

st.divider()
st.header("5. Déduplication et réduction du bruit")

st.write(
    "Analyse de l'historique des alertes pour identifier "
    "les événements répétés dans une fenêtre de cinq minutes."
)

st.info(
    "Cette analyse est effectuée en mémoire. "
    "Le fichier alerts.json original n'est pas modifié."
)

if st.button(
    "🔎 Analyser l'historique des alertes",
    type="primary",
    key="analyze_alert_history"
):
    try:
        with st.spinner("Chargement de l'historique des alertes..."):
            historical_alerts = manager.get_alerts()

        if not historical_alerts:
            st.warning("Aucune alerte dans l'historique.")

        else:
            reset_analysis_state()

            with st.spinner("Déduplication des alertes..."):
                dedup_result = deduplicator.deduplicate(historical_alerts)
                st.session_state["dedup_result"] = dedup_result

            with st.spinner("Corrélation intelligente avec DBSCAN..."):
                unique_alerts = dedup_result.get("unique_alerts", [])
                correlation_result = correlator.correlate(unique_alerts)
                st.session_state["correlation_result"] = correlation_result

            with st.spinner("Calcul des scores de risque..."):
                incidents = correlation_result.get("incidents", [])
                scoring_result = risk_scorer.score_incidents(incidents)

                # score_incidents retourne un dictionnaire ;
                # la liste réelle se trouve dans ["incidents"].
                scored_incidents = scoring_result.get("incidents", [])
                enriched_incidents = [
                    enrich_with_mitre(incident)
                    for incident in scored_incidents
                ]

                st.session_state["risk_scoring_result"] = scoring_result
                st.session_state["scored_incidents"] = enriched_incidents

            st.success(
                "Analyse complète terminée : déduplication, "
                "corrélation, scoring et MITRE ATT&CK."
            )
            st.write("Nombre d'incidents candidats :", len(enriched_incidents))

    except Exception as e:
        st.error(f"Erreur pendant l'analyse : {e}")


# ============================================================
# 11. RESULTATS DE DEDUPLICATION
# ============================================================

if "dedup_result" in st.session_state:
    try:
        result = st.session_state["dedup_result"]

        total = result.get("total_alerts", 0)
        unique = result.get("unique_count", 0)
        duplicates = result.get("duplicates_count", 0)
        groups = result.get("duplicate_groups", [])

        reduction = duplicates / total * 100 if total > 0 else 0

        st.subheader("Indicateurs de déduplication")

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Alertes historiques", f"{total:,}")
        d2.metric("Alertes uniques", f"{unique:,}")
        d3.metric("Doublons", f"{duplicates:,}")
        d4.metric("Réduction du bruit", f"{reduction:.2f}%")

        st.progress(min(reduction / 100, 1.0))

        st.subheader("Répartition des doublons par attaque")

        if groups:
            attack_counts = pd.Series([
                group.get("representative", {}).get("attack_type", "Unknown")
                for group in groups
            ]).value_counts()
            st.bar_chart(attack_counts)
        else:
            st.info("Aucun groupe de doublons détecté.")

        st.subheader("Alertes uniques")

        unique_df = pd.DataFrame(result.get("unique_alerts", []))

        if not unique_df.empty:
            st.dataframe(unique_df, use_container_width=True)

            st.download_button(
                "📥 Télécharger les alertes uniques",
                data=unique_df.to_csv(index=False).encode("utf-8"),
                file_name="soc_unique_alerts.csv",
                mime="text/csv"
            )

        st.subheader("Groupes de doublons")

        for index, group in enumerate(groups):
            representative = group.get("representative", {})
            occurrences = group.get("occurrences", [])
            attack_type = representative.get("attack_type", "Unknown")
            duplicate_count = group.get("duplicate_count", len(occurrences))

            with st.expander(
                f"Groupe {index + 1} — {attack_type} "
                f"({duplicate_count} doublon(s))"
            ):
                st.write("Alerte représentative")
                st.json(representative)
                st.write("Occurrences regroupées")
                st.dataframe(
                    pd.DataFrame(occurrences),
                    use_container_width=True
                )

    except Exception as e:
        st.error(f"Erreur d'affichage de la déduplication : {e}")
        st.exception(e)


# ============================================================
# 12. CORRELATION DES INCIDENTS
# ============================================================

st.divider()
st.header("6. Corrélation intelligente des incidents")

st.write(
    "Le moteur DBSCAN recherche des groupes d'alertes "
    "présentant des caractéristiques comportementales similaires."
)

st.warning(
    "Les regroupements produits sont des incidents candidats. "
    "Ils ne constituent pas une preuve d'un même acteur ou d'une "
    "même attaque."
)

if "correlation_result" not in st.session_state:
    st.info(
        "Cliquez sur « Analyser l'historique des alertes » "
        "pour lancer la corrélation et la priorisation."
    )

else:
    try:
        correlation = st.session_state["correlation_result"]
        scored_incidents = st.session_state.get("scored_incidents", [])

        st.subheader("Indicateurs de corrélation")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Alertes avec contexte", correlation.get("total_alerts_with_context", 0))
        c2.metric("Alertes corrélées", correlation.get("correlated_alerts", 0))
        c3.metric("Alertes non corrélées", correlation.get("uncorrelated_alerts", 0))
        c4.metric("Incidents candidats", correlation.get("incident_count", 0))

        st.caption(f"Méthode : {correlation.get('method', 'DBSCAN')}")

        st.subheader("Limites de la corrélation")
        for limitation in correlation.get("limitations", []):
            st.write(f"- {limitation}")

        st.divider()
        st.subheader("7. Priorisation des incidents")

        if scored_incidents:
            incidents_df = pd.DataFrame(scored_incidents)

            display_columns = [
                "priority_rank",
                "attack_type",
                "alert_count",
                "risk_score",
                "risk_level",
                "correlation_score",
            ]
            available_columns = [
                col for col in display_columns if col in incidents_df.columns
            ]

            st.dataframe(
                incidents_df[available_columns],
                use_container_width=True,
                hide_index=True
            )

            if "risk_level" in incidents_df.columns:
                st.subheader("Distribution des risques")
                st.bar_chart(incidents_df["risk_level"].value_counts())

            st.subheader("Détails des incidents")

            for index, incident in enumerate(scored_incidents[:10]):
                attack_type = incident.get("attack_type", "Unknown")
                risk_level = incident.get("risk_level", "UNKNOWN")
                risk_score = incident.get("risk_score", 0)
                alert_count = incident.get("alert_count", 0)

                with st.expander(
                    f"Incident {index + 1} — {attack_type} "
                    f"| {risk_level} | Score {risk_score}"
                ):
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Type d'attaque", attack_type)
                    col_b.metric("Alertes", alert_count)
                    col_c.metric("Score de risque", risk_score)

                    st.write("Niveau :", risk_level)

                    if "risk_explanation" in incident:
                        st.write(incident["risk_explanation"])

                    if "risk_breakdown" in incident:
                        st.write("Décomposition du score")
                        st.json(incident["risk_breakdown"])

                    st.write("MITRE ATT&CK — hypothèses candidates")
                    st.json(incident.get("mitre", {}))

            st.download_button(
                "📥 Télécharger les incidents scorés",
                data=incidents_df.to_csv(index=False).encode("utf-8"),
                file_name="soc_scored_incidents.csv",
                mime="text/csv"
            )

        else:
            st.warning(
                "Aucun incident candidat n'a été produit par la corrélation. "
                "Le rapport LLM ne peut pas être généré sans incident."
            )

    except Exception as e:
        st.error(f"Erreur d'affichage de la corrélation : {e}")
        st.exception(e)


# ============================================================
# 13. GENERATION DE RAPPORTS LLM
# ============================================================

st.divider()
st.header("8. Analyse intelligente par LLM")

st.markdown(
    """
    Le module LLM utilise **Qwen2.5:3B via Ollama** pour
    analyser un incident et produire un rapport SOC structuré.

    Le rapport est généré uniquement lorsque l'analyste le demande.
    """
)

st.info(
    "Le LLM fournit une aide à l'analyse. "
    "Il ne prend aucune décision de sécurité automatique."
)

st.subheader("État du module IA")

diagnostic_col1, diagnostic_col2 = st.columns(2)

diagnostic_col1.metric(
    "Générateur LLM",
    "Initialisé" if llm_generator is not None else "Indisponible"
)

available_incidents = st.session_state.get("scored_incidents", [])

diagnostic_col2.metric(
    "Incidents disponibles",
    len(available_incidents)
)

st.caption(
    "Modèle configuré : Qwen2.5:3B | "
    "Serveur Ollama : http://localhost:11434"
)

if "scored_incidents" not in st.session_state:
    st.warning(
        "Veuillez d'abord cliquer sur « Analyser l'historique "
        "des alertes » pour effectuer la corrélation et le scoring."
    )

elif not available_incidents:
    st.warning(
        "La corrélation n'a produit aucun incident candidat. "
        "Le moteur LLM est initialisé, mais il n'a aucun incident à analyser."
    )

else:
    incidents = available_incidents

    st.success(
        f"{len(incidents)} incident(s) disponible(s) pour l'analyse IA."
    )

    def incident_label(index):
        incident = incidents[index]
        return (
            f"Incident {index + 1} | "
            f"{incident.get('attack_type', 'Unknown')} | "
            f"{incident.get('risk_level', 'UNKNOWN')} | "
            f"Score : {incident.get('risk_score', 0)}"
        )

    selected_index = st.selectbox(
        "Sélectionner un incident à analyser",
        options=list(range(len(incidents))),
        format_func=incident_label,
        key="llm_selected_incident"
    )

    selected_incident = incidents[selected_index]

    st.subheader("Incident sélectionné")

    l1, l2, l3 = st.columns(3)
    l1.metric("Type d'attaque", selected_incident.get("attack_type", "Unknown"))
    l2.metric("Score de risque", selected_incident.get("risk_score", 0))
    l3.metric("Alertes regroupées", selected_incident.get("alert_count", 0))

    st.write(
        "**Niveau de risque :**",
        selected_incident.get("risk_level", "UNKNOWN")
    )

    st.write("**MITRE ATT&CK — techniques candidates :**")

    mitre = selected_incident.get("mitre", {})

    for technique in mitre.get("techniques", []):
        st.write(f"- {technique['id']} : {technique['name']}")

    st.divider()
    st.subheader("Génération du rapport SOC")

    if st.button(
        "✨ Générer le rapport avec Qwen",
        type="primary",
        key="generate_llm_report"
    ):
        with st.spinner(
            "Qwen analyse l'incident. "
            "Cette opération peut prendre quelques minutes..."
        ):
            try:
                result = llm_generator.generate_report(selected_incident)
                st.session_state["llm_report_result"] = result

            except Exception as e:
                st.session_state["llm_report_result"] = {
                    "status": "ERROR",
                    "error": str(e)
                }

            st.session_state["llm_report_incident_index"] = selected_index

    report_result = st.session_state.get("llm_report_result")
    report_index = st.session_state.get("llm_report_incident_index")

    if report_result is not None and report_index == selected_index:

        status = report_result.get("status")

        if status == "SUCCESS":
            report = report_result.get("report", {})

            st.success(
                "Rapport généré avec succès par "
                + report_result.get("model", "Qwen")
            )

            st.divider()

            st.subheader("Executive Summary")
            st.write(report.get("executive_summary", ""))

            st.subheader("Analyse technique")
            st.write(report.get("technical_analysis", ""))

            st.subheader("Analyse MITRE ATT&CK")
            st.write(report.get("mitre_analysis", ""))

            st.subheader("Interprétation du risque")
            st.write(report.get("risk_interpretation", ""))

            st.subheader("Recommandations")
            for recommendation in report.get("recommendations", []):
                st.markdown(f"- {recommendation}")

            st.subheader("Limitations")
            for limitation in report.get("limitations", []):
                st.markdown(f"- {limitation}")

            st.subheader("Verdict de l'analyste IA")
            st.info(report.get("analyst_verdict", ""))

            st.download_button(
                "📥 Télécharger le rapport JSON",
                data=json.dumps(
                    report,
                    ensure_ascii=False,
                    indent=4
                ).encode("utf-8"),
                file_name="soc_llm_incident_report.json",
                mime="application/json"
            )

        else:
            st.error(f"Échec de génération : {status}")
            st.write(report_result.get("error", "Erreur inconnue"))


# ============================================================
# 14. PIED DE PAGE
# ============================================================

st.divider()

st.caption(
    "SOC-INTELLIGENT | Prototype expérimental de cybersécurité "
    "| LightGBM + DBSCAN + MITRE ATT&CK + Qwen2.5:3B"
)