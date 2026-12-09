"""Streamlit Interactive Dashboard & Soutenance Console (PROJET 13 — S7 & S9).

Connects automatically to the FastAPI backend (`SENTINEL_API_URL`, default
`http://127.0.0.1:8000`) when running, and seamlessly falls back to the local
in-process `SentinelEngine` if launched standalone (`streamlit run dashboard/app.py`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import DEMO_CATALOG
from sentinel.config import (
    ARTIFACTS_DIR,
    DEFAULT_ALERT_THRESHOLD,
    DEFAULT_WINDOW_MINUTES,
    SOUTENANCE_DIR,
)
from sentinel.evaluation import run_full_evaluation
from sentinel.features import FEATURE_DESCRIPTIONS_FR
from sentinel.ml_models import SentinelEngine, load_or_train_models
from sentinel.validator import CloudTrailFormatError, validate_cloudtrail_json

API_URL = os.getenv("SENTINEL_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="CloudTrail Sentinel — PROJET 13 (IA & Cloud)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 10px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _local_engine() -> SentinelEngine:
    return SentinelEngine(load_or_train_models())


def _check_api_online() -> bool:
    try:
        r = requests.get(f"{API_URL}/api/health", timeout=1.2)
        return r.status_code == 200
    except requests.RequestException:
        return False


def _init_local_state() -> None:
    if "local_records" not in st.session_state:
        st.session_state["local_records"] = []
    if "local_sources" not in st.session_state:
        st.session_state["local_sources"] = []
    if "last_analysis" not in st.session_state:
        st.session_state["last_analysis"] = None
    if "last_error" not in st.session_state:
        st.session_state["last_error"] = None


def _reset_stream(api_online: bool) -> None:
    st.session_state["local_records"] = []
    st.session_state["local_sources"] = []
    st.session_state["last_analysis"] = None
    st.session_state["last_error"] = None
    if api_online:
        try:
            requests.post(f"{API_URL}/api/session/reset", timeout=3)
        except requests.RequestException:
            pass


def _ingest_demo(demo_id: str, *, append: bool, win_min: int, threshold: float, api_online: bool) -> None:
    st.session_state["last_error"] = None
    if api_online:
        try:
            resp = requests.post(
                f"{API_URL}/api/session/demo/{demo_id}",
                params={"append": append, "window_minutes": win_min, "threshold": threshold},
                timeout=15,
            )
            if resp.status_code == 200:
                st.session_state["last_analysis"] = resp.json()
                return
            st.session_state["last_error"] = resp.text
            return
        except requests.RequestException:
            pass

    # Standalone local fallback
    if not append:
        st.session_state["local_records"] = []
        st.session_state["local_sources"] = []
    fpath = SOUTENANCE_DIR / DEMO_CATALOG[demo_id]["file"]
    raw_text = fpath.read_text(encoding="utf-8")
    records, last_val = validate_cloudtrail_json(raw_text, source_name=fpath.name)
    existing = {r["eventID"] for r in st.session_state["local_records"]}
    added = 0
    for rec in records:
        d = rec.model_dump(mode="json")
        if d["eventID"] not in existing:
            existing.add(d["eventID"])
            st.session_state["local_records"].append(d)
            added += 1
    st.session_state["local_sources"].append(f"{fpath.name} (+{added})")
    res = _local_engine().analyze_payload(
        {"Records": st.session_state["local_records"]},
        source_name=" + ".join(st.session_state["local_sources"]),
        window_minutes=win_min,
        threshold=threshold,
    )
    res.validation = last_val
    st.session_state["last_analysis"] = res.model_dump(mode="json")


def _ingest_custom_text(text: str, filename: str, *, append: bool, win_min: int, threshold: float, api_online: bool) -> None:
    st.session_state["last_error"] = None
    if not append:
        _reset_stream(api_online)
    if api_online:
        try:
            resp = requests.post(
                f"{API_URL}/api/session/ingest",
                json={
                    "payload": text,
                    "source_name": filename,
                    "window_minutes": win_min,
                    "threshold": threshold,
                },
                timeout=20,
            )
            if resp.status_code == 200:
                st.session_state["last_analysis"] = resp.json()
            else:
                detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
                st.session_state["last_error"] = f"Erreur de validation JSON ({resp.status_code}) : {detail}"
            return
        except requests.RequestException:
            pass

    try:
        records, last_val = validate_cloudtrail_json(text, source_name=filename)
    except CloudTrailFormatError as exc:
        st.session_state["last_error"] = f"Erreur de format JSON : {exc}"
        return

    existing = {r["eventID"] for r in st.session_state["local_records"]}
    added = 0
    for rec in records:
        d = rec.model_dump(mode="json")
        if d["eventID"] not in existing:
            existing.add(d["eventID"])
            st.session_state["local_records"].append(d)
            added += 1
    st.session_state["local_sources"].append(f"{filename} (+{added})")
    res = _local_engine().analyze_payload(
        {"Records": st.session_state["local_records"]},
        source_name=" + ".join(st.session_state["local_sources"]),
        window_minutes=win_min,
        threshold=threshold,
    )
    res.validation = last_val
    st.session_state["last_analysis"] = res.model_dump(mode="json")


def _load_eval_report(api_online: bool) -> dict[str, Any]:
    if api_online:
        try:
            r = requests.get(f"{API_URL}/api/evaluation", timeout=10)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
    p = ARTIFACTS_DIR / "evaluation_report.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return run_full_evaluation()


_init_local_state()
api_online = _check_api_online()

# =========================================================================== #
# SIDEBAR
# =========================================================================== #
with st.sidebar:
    st.title("🛡️ CloudTrail Sentinel")
    st.caption("**PROJET 13** — Détection d'anomalies IAM sur journaux AWS CloudTrail (Règles + IF + RF)")

    if api_online:
        st.success(f"API FastAPI connectée ({API_URL})")
    else:
        st.info("Mode autonome local actif (moteur Python direct sans serveur externe)")

    st.divider()
    st.subheader("⚙️ Paramètres d'agrégation")
    win_min = st.select_slider(
        "Fenêtre temporelle (minutes)",
        options=[5, 10, 15, 30, 60],
        value=DEFAULT_WINDOW_MINUTES,
        help="Taille de la fenêtre pandas utilisée pour agréger les événements par identité IAM.",
    )
    threshold = float(
        st.slider(
            "Seuil d'alerte (score 0–100)",
            min_value=25,
            max_value=85,
            value=int(DEFAULT_ALERT_THRESHOLD),
            step=5,
        )
    )

    st.divider()
    st.subheader("🎓 Flux de Soutenance (S9)")
    st.caption("Déroulement demandé : **1)** Importer l'activité normale → **2)** Injecter la séquence d'escalade de privilèges.")

    if st.button("1️⃣ Importer Activité Normale (95 évts)", use_container_width=True, type="primary"):
        _ingest_demo("normal", append=False, win_min=win_min, threshold=threshold, api_online=api_online)

    if st.button("2️⃣ + Injecter Escalade Privilèges (SC1)", use_container_width=True):
        _ingest_demo("sc1_escalation", append=True, win_min=win_min, threshold=threshold, api_online=api_online)

    with st.expander("Autres scénarios de laboratoire (SC2, SC3, Mixte)"):
        if st.button("➕ Injecter SC2 (Recon + Clés)", use_container_width=True):
            _ingest_demo("sc2_recon", append=True, win_min=win_min, threshold=threshold, api_online=api_online)
        if st.button("➕ Injecter SC3 (Sabotage CloudTrail)", use_container_width=True):
            _ingest_demo("sc3_evasion", append=True, win_min=win_min, threshold=threshold, api_online=api_online)
        if st.button("📊 Charger Journée Complète Mixte", use_container_width=True):
            _ingest_demo("mixed_full", append=False, win_min=win_min, threshold=threshold, api_online=api_online)

    if st.button("🗑️ Réinitialiser le flux", use_container_width=True):
        _reset_stream(api_online)
        st.rerun()

# =========================================================================== #
# HEADER & TABS
# =========================================================================== #
st.markdown("## 🛡️ CloudTrail Sentinel — Détection d'Anomalies IAM Hybride (IA & Cloud)")
st.markdown(
    "Validation **Pydantic** · Agrégation comportementale **pandas** · "
    "Comparaison **Baseline Heuristique** vs **Isolation Forest** vs **Random Forest** (**scikit-learn**)."
)

if st.session_state["last_error"]:
    st.error(st.session_state["last_error"])

tab_demo, tab_timeline, tab_clues, tab_compare, tab_eval = st.tabs(
    [
        "📥 1. Ingestion & Validation JSON",
        "📅 2. Chronologie & Anomalies / Utilisateur",
        "🔍 3. Indices d'Investigation & Événements",
        "⚖️ 4. Comparaison Baseline vs IF vs RF",
        "📈 5. Évaluation S8 (Recall, FPR, Délai & Limites)",
    ]
)

analysis: dict[str, Any] | None = st.session_state["last_analysis"]

# --------------------------------------------------------------------------- #
# TAB 1 — INGESTION & VALIDATION JSON
# --------------------------------------------------------------------------- #
with tab_demo:
    col_up, col_guide = st.columns([3, 2])
    with col_up:
        st.subheader("Importer un journal AWS CloudTrail (`.json` / `.jsonl`)")
        uploaded = st.file_uploader(
            "Glissez un fichier CloudTrail JSON officiel (`{'Records': [...]}` ou JSONL)",
            type=["json", "jsonl", "txt"],
        )
        append_mode = st.checkbox("Ajouter au flux existant (cumuler avec l'activité déjà chargée)", value=True)
        if uploaded is not None and st.button("Valider & Analyser le fichier importé", type="primary"):
            raw_str = uploaded.getvalue().decode("utf-8", errors="replace")
            _ingest_custom_text(
                raw_str,
                uploaded.name,
                append=append_mode,
                win_min=win_min,
                threshold=threshold,
                api_online=api_online,
            )
            analysis = st.session_state["last_analysis"]

    with col_guide:
        st.info(
            "**Protocole de démonstration Soutenance (barre latérale gauche) :**\n"
            "1. Cliquez sur **1️⃣ Importer Activité Normale** : observez 95 événements validés sur 8 identités avec **0 fausse alerte** sur la Baseline et la Random Forest.\n"
            "2. Cliquez sur **2️⃣ + Injecter Escalade Privilèges (SC1)** : observez l'apparition immédiate du pic critique sur `bob.dupont`, le détail des 3 scores et les preuves JSON."
        )

    if analysis is not None:
        val = analysis["validation"]
        st.divider()
        st.subheader("Rapport de Validation Schéma Pydantic (`CloudTrailRecord`)")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Événements lus (lot)", val["total_raw_records"])
        c2.metric("Valides (lot)", val["valid_records"])
        c3.metric("Doublons ignorés", val["duplicate_records"])
        c4.metric("Rejetés (schéma)", val["rejected_records"])
        c5.metric("Total cumulé en session", analysis["total_events"])

        if val["errors"]:
            st.warning("Enregistrements rejetés par la validation Pydantic :")
            st.dataframe(pd.DataFrame(val["errors"]), use_container_width=True)
    else:
        st.warning("Aucun journal chargé pour l'instant. Cliquez sur **1️⃣ Importer Activité Normale** dans le panneau gauche pour démarrer.")

# --------------------------------------------------------------------------- #
# TAB 2 — CHRONOLOGIE & ANOMALIES PAR UTILISATEUR
# --------------------------------------------------------------------------- #
with tab_timeline:
    if not analysis or analysis["total_events"] == 0:
        st.info("Chargez d'abord un journal CloudTrail (onglet 1 ou boutons de soutenance à gauche).")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Événements analysés", analysis["total_events"])
        k2.metric("Identités IAM actives", analysis["total_identities"])
        k3.metric(f"Fenêtres ({analysis['window_minutes']} min)", analysis["total_windows"])
        k4.metric("Utilisateurs en anomalie", analysis["anomalous_users_count"])

        # Interactive Plotly Chronology
        st.subheader("Chronologie des scores d'anomalie par fenêtre temporelle et utilisateur")
        tl_df = pd.DataFrame(analysis["timeline"])
        tl_df["window_start"] = pd.to_datetime(tl_df["window_start"])

        fig_tl = px.scatter(
            tl_df,
            x="window_start",
            y="hybrid_score",
            color="identity_name",
            size="event_count",
            symbol="is_anomalous",
            hover_data=["baseline_score", "isolation_forest_score", "random_forest_score", "top_reason"],
            labels={
                "window_start": "Horodatage fenêtre (UTC)",
                "hybrid_score": "Score de risque (0–100)",
                "identity_name": "Identité IAM",
                "is_anomalous": "Anomalie",
            },
            height=400,
        )
        fig_tl.add_hline(
            y=analysis["alert_threshold"],
            line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"Seuil d'alerte ({analysis['alert_threshold']})",
        )
        fig_tl.update_yaxes(range=[-3, 105])
        st.plotly_chart(fig_tl, use_container_width=True)

        # Per-User Anomaly Table
        st.subheader("Synthèse des anomalies par identité IAM")
        users_rows = []
        for u in analysis["users"]:
            users_rows.append(
                {
                    "Statut": "🚨 ANOMALIE" if u["is_anomalous"] else "✅ Normal",
                    "Sévérité": u["severity"].upper(),
                    "Identité IAM": u["identity_name"],
                    "Type": u["identity_type"],
                    "Événements": u["total_events"],
                    "Fenêtres suspectes": f"{u['anomalous_windows']} / {u['total_windows']}",
                    "Score Baseline (Règles)": u["max_baseline_score"],
                    "Score Isolation Forest": u["max_isolation_forest_score"],
                    "Score Random Forest": u["max_random_forest_score"],
                    "Score Hybride": u["max_hybrid_score"],
                    "IPs observées": ", ".join(u["distinct_ips"]),
                    "Règles déclenchées": ", ".join(u["triggered_rules"]) or "—",
                }
            )
        st.dataframe(pd.DataFrame(users_rows), use_container_width=True, hide_index=True)

# --------------------------------------------------------------------------- #
# TAB 3 — INDICES D'INVESTIGATION & ÉVÉNEMENTS BRUTS
# --------------------------------------------------------------------------- #
with tab_clues:
    if not analysis or analysis["total_events"] == 0:
        st.info("Chargez d'abord un journal CloudTrail.")
    else:
        user_names = [u["identity_name"] for u in analysis["users"]]
        selected_user = st.selectbox("Choisir une identité IAM à investiguer :", user_names)

        user_obj = next(u for u in analysis["users"] if u["identity_name"] == selected_user)
        u_wins = [w for w in analysis["windows"] if w["identity_name"] == selected_user]
        u_evts = [e for e in analysis["events"] if e["identity_name"] == selected_user]

        c_a, c_b, c_c, c_d = st.columns(4)
        c_a.metric("Score Hybride Max", f"{user_obj['max_hybrid_score']:.1f} / 100")
        c_b.metric("Baseline (Règles)", f"{user_obj['max_baseline_score']:.1f}")
        c_c.metric("Isolation Forest", f"{user_obj['max_isolation_forest_score']:.1f}")
        c_d.metric("Random Forest", f"{user_obj['max_random_forest_score']:.1f}")

        st.markdown("#### 🔎 Indices d'investigation explicables (Règles + Déviations ML)")
        if not user_obj["top_clues"]:
            st.success("Aucune anomalie ni règle déclenchée pour cette identité : comportement conforme au profil habituel.")
        else:
            for clue in user_obj["top_clues"]:
                badge = {
                    "baseline_rule": "📏 RÈGLE HEURISTIQUE",
                    "isolation_forest": "🌲 ISOLATION FOREST (Non supervisé)",
                    "random_forest": "🎯 RANDOM FOREST (Supervisé)",
                }.get(clue["source"], clue["source"])
                st.markdown(
                    f"- **{badge}** · `{clue['code']}` — **{clue['title']}** *(Impact : {clue['impact_score']}/100)*  \n"
                    f"  {clue['detail']}  \n"
                    f"  *Événements liés :* `{', '.join(clue['related_event_ids'][:4])}`"
                )

        st.markdown("#### 📦 Vecteurs comportementaux par fenêtre temporelle (`pandas`)")
        win_table = []
        for w in u_wins:
            row = {
                "Fenêtre (UTC)": w["window_start"],
                "Nb Évts": w["event_count"],
                "Baseline": w["baseline_score"],
                "IsolationForest": w["isolation_forest_score"],
                "RandomForest": w["random_forest_score"],
                "Hybride": w["hybrid_score"],
                "Actions": ", ".join(dict.fromkeys(w["event_names"])),
            }
            row.update(w["features"])
            win_table.append(row)
        st.dataframe(pd.DataFrame(win_table), use_container_width=True, hide_index=True)

        st.markdown("#### 📜 Journal séquentiel des événements CloudTrail de l'identité")
        st.dataframe(
            pd.DataFrame(u_evts)[
                [
                    "event_time",
                    "event_name",
                    "event_source",
                    "source_ip",
                    "mfa_used",
                    "is_error",
                    "error_code",
                    "target_entity",
                    "raw_summary",
                    "event_id",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

# --------------------------------------------------------------------------- #
# TAB 4 — COMPARAISON DES APPROCHES SUR LE FLUX COURANT
# --------------------------------------------------------------------------- #
with tab_compare:
    if not analysis or analysis["total_windows"] == 0:
        st.info("Chargez un flux contenant des événements (idéalement **Journée Complète Mixte** dans la barre latérale) pour comparer les 3 moteurs.")
    else:
        st.subheader("Comparaison des fenêtres signalées sur le flux actif")
        fm = analysis["flagged_windows_by_model"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fenêtres signalées — Baseline", fm["baseline"])
        m2.metric("Fenêtres signalées — Isolation Forest", fm["isolation_forest"])
        m3.metric("Fenêtres signalées — Random Forest", fm["random_forest"])
        m4.metric("Fenêtres signalées — Consensus Hybride", fm["hybrid"])

        w_df = pd.DataFrame(analysis["windows"])
        melt_df = w_df.melt(
            id_vars=["window_id", "identity_name", "window_start"],
            value_vars=["baseline_score", "isolation_forest_score", "random_forest_score"],
            var_name="Modèle",
            value_name="Score",
        )
        fig_cmp = px.bar(
            melt_df[melt_df["Score"] > 5.0],
            x="window_id",
            y="Score",
            color="Modèle",
            barmode="group",
            title="Comparaison côte-à-côte des scores (fenêtres non nulles)",
            height=420,
        )
        fig_cmp.add_hline(y=analysis["alert_threshold"], line_dash="dash", line_color="#dc2626")
        st.plotly_chart(fig_cmp, use_container_width=True)

        st.caption(
            "Observation clé : Isolation Forest détecte les rafales comportementales (reconnaissance IAM) sans étiquettes "
            "mais peut sur-réagir aux maintenances légitimes d'alice.martin ; la Baseline excelle sur les signatures unitaires "
            "(StopLogging, AssumeRole externe) avec 0 faux positif."
        )

# --------------------------------------------------------------------------- #
# TAB 5 — ÉVALUATION QUANTITATIVE S8 & LIMITES DE GÉNÉRALISATION CLOUD
# --------------------------------------------------------------------------- #
with tab_eval:
    eval_rep = _load_eval_report(api_online)
    cs = eval_rep["corpus_summary"]

    st.subheader("Protocole expérimental hors-échantillon (`eval_corpus.json` — S8)")
    st.markdown(
        f"Évaluation mesurée strictement sur un corpus **indépendant** de **{cs['total_events']} événements** "
        f"agrégés en **{cs['total_windows']} fenêtres de {cs['window_minutes']} min** "
        f"({cs['normal_windows']} normales, {cs['anomalous_windows']} anormales couvrant **{cs['total_attack_episodes']} épisodes d'attaque**, "
        "dont des variantes furtives absentes de l'entraînement)."
    )

    # 1. Global Metrics Table
    gm_rows = []
    for k, m in eval_rep["global_metrics"].items():
        gm_rows.append(
            {
                "Approche": m["label"],
                "Précision": m["precision"],
                "Recall (Fenêtres)": m["recall"],
                "F1-Score": m["f1"],
                "FPR Global": m["fpr"],
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "TP": m["tp"],
                "FP": m["fp"],
                "FN": m["fn"],
                "TN": m["tn"],
            }
        )
    st.markdown("#### 1. Performances globales comparées")
    st.dataframe(pd.DataFrame(gm_rows), use_container_width=True, hide_index=True)

    # 2. Recall per Scenario + Detection Latency side-by-side
    col_sc, col_lat = st.columns(2)
    with col_sc:
        st.markdown("#### 2. Recall par scénario (S5 & S8)")
        sc_rows = []
        for s in eval_rep["scenario_comparison"]:
            sc_rows.append(
                {
                    "Scénario": s["scenario_name"],
                    "Baseline (Fenêtres)": s["baseline_window_recall"],
                    "Baseline (Épisodes)": s["baseline_episodes_detected"],
                    "Isolation Forest (Fenêtres)": s["isolation_forest_window_recall"],
                    "Isolation Forest (Épisodes)": s["isolation_forest_episodes_detected"],
                    "Random Forest (Fenêtres)": s["random_forest_window_recall"],
                    "Random Forest (Épisodes)": s["random_forest_episodes_detected"],
                }
            )
        st.dataframe(pd.DataFrame(sc_rows), use_container_width=True, hide_index=True)

    with col_lat:
        st.markdown("#### 3. Délai moyen de détection Δt (secondes)")
        lat_rows = []
        for k, linfo in eval_rep["latency_summary"].items():
            lat_rows.append(
                {
                    "Approche": eval_rep["global_metrics"][k]["label"],
                    "Épisodes détectés": f"{linfo['detected_episodes']}/{linfo['total_episodes']}",
                    "Δt Moyen (s)": linfo["mean_latency_sec"],
                    "Δt Médian (s)": linfo["median_latency_sec"],
                    "SC1 (s)": linfo["by_scenario_mean_sec"].get("SC1_PRIVILEGE_ESCALATION"),
                    "SC2 (s)": linfo["by_scenario_mean_sec"].get("SC2_RECON_PERSISTENCE"),
                    "SC3 (s)": linfo["by_scenario_mean_sec"].get("SC3_DEFENSE_EVASION"),
                }
            )
        st.dataframe(pd.DataFrame(lat_rows), use_container_width=True, hide_index=True)

    # 3. FPR per Identity + RF Feature Importances
    col_fpr, col_imp = st.columns(2)
    with col_fpr:
        st.markdown("#### 4. Faux positifs par identité IAM (`FPR`)")
        fpr_df = pd.DataFrame(eval_rep["fpr_by_identity"])
        fig_fpr = px.bar(
            fpr_df,
            x="identity_name",
            y=["baseline_fpr", "isolation_forest_fpr", "random_forest_fpr"],
            barmode="group",
            labels={"value": "Taux de Faux Positifs (FPR)", "identity_name": "Identité IAM"},
            height=340,
        )
        st.plotly_chart(fig_fpr, use_container_width=True)

    with col_imp:
        st.markdown("#### 5. Importance des variables comportementales (Random Forest)")
        imp_items = [
            {"Variable": FEATURE_DESCRIPTIONS_FR.get(k, k), "Code": k, "Importance": v}
            for k, v in list(eval_rep["rf_feature_importances"].items())[:10]
        ]
        fig_imp = px.bar(
            pd.DataFrame(imp_items).iloc[::-1],
            x="Importance",
            y="Code",
            orientation="h",
            hover_data=["Variable"],
            height=340,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    # 4. Error Cases & Critical Cloud Generalization Limits
    st.markdown("#### 6. Analyse critique des erreurs (Faux Positifs & Faux Négatifs observés)")
    st.dataframe(pd.DataFrame(eval_rep["error_cases"]), use_container_width=True, hide_index=True)

    st.markdown("#### 7. Limites méthodologiques : Pourquoi les données simulées ne prouvent PAS une généralisation Cloud")
    for lim in eval_rep["cloud_generalization_limits"]:
        st.warning(f"**{lim['id']} — {lim['title']}** : {lim['detail']}")
