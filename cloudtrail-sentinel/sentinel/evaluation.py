"""Quantitative Benchmark & Error Analysis (PROJET 13 — S8).

Computes strictly on the held-out evaluation corpus (`eval_corpus.json`):
  1. Global classification metrics (Precision, Recall, F1, FPR, ROC-AUC, PR-AUC, Confusion Matrix)
  2. Recall per Scenario (window-level AND attack-episode level across SC1, SC2, SC3)
  3. False Positive Rate (FPR) per IAM Identity
  4. Detection Latency (Δt in seconds from attack start to detection)
  5. Concrete False Positive / False Negative post-mortem cases + Cloud generalization limits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sentinel.config import ARTIFACTS_DIR, CORPUS_DIR, DEFAULT_ALERT_THRESHOLD
from sentinel.features import events_to_dataframe
from sentinel.ml_models import SentinelEngine, load_or_train_models, map_window_labels
from sentinel.scenarios import SCENARIO_DEFINITIONS
from sentinel.validator import validate_cloudtrail_json

MODEL_KEYS: tuple[tuple[str, str, str], ...] = (
    ("baseline", "baseline_score", "baseline_flagged"),
    ("isolation_forest", "isolation_forest_score", "isolation_forest_flagged"),
    ("random_forest", "random_forest_score", "random_forest_flagged"),
    ("hybrid", "hybrid_score", "hybrid_flagged"),
)

MODEL_LABELS_FR: dict[str, str] = {
    "baseline": "Baseline (Règles heuristiques)",
    "isolation_forest": "Isolation Forest (Non supervisé)",
    "random_forest": "Random Forest (Supervisé)",
    "hybrid": "Score Hybride (Consensus)",
}


def run_full_evaluation(
    *,
    eval_json_path: Path = CORPUS_DIR / "eval_corpus.json",
    eval_labels_path: Path = CORPUS_DIR / "eval_labels.csv",
    artifacts_dir: Path = ARTIFACTS_DIR,
    threshold: float = DEFAULT_ALERT_THRESHOLD,
) -> dict[str, Any]:
    """Run held-out S8 evaluation and persist `evaluation_report.json`."""
    bundle = load_or_train_models(artifacts_dir=artifacts_dir)
    engine = SentinelEngine(bundle=bundle)

    raw_text = eval_json_path.read_text(encoding="utf-8")
    records, val_report = validate_cloudtrail_json(raw_text, source_name=eval_json_path.name)
    labels_df = pd.read_csv(eval_labels_path)

    events_df = events_to_dataframe(records, window_minutes=bundle.window_minutes)
    scored_df, base_map = engine.score_windows_dataframe(
        events_df, window_minutes=bundle.window_minutes, threshold=threshold
    )
    eval_df = map_window_labels(scored_df, labels_df)

    y_true = eval_df["is_anomaly"].to_numpy(dtype=int)

    # ------------------------------------------------------------------ #
    # 1. Global Window Metrics per Model
    # ------------------------------------------------------------------ #
    global_metrics: dict[str, dict[str, Any]] = {}
    for m_key, score_col, flag_col in MODEL_KEYS:
        y_pred = eval_df[flag_col].astype(int).to_numpy()
        y_score = eval_df[score_col].to_numpy(dtype=float) / 100.0
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fpr = float(fp) / max(float(fp + tn), 1.0)

        global_metrics[m_key] = {
            "label": MODEL_LABELS_FR[m_key],
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "fpr": round(fpr, 4),
            "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
            "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        }

    # ------------------------------------------------------------------ #
    # 2. Recall per Scenario (Window-level & Attack-Instance-level)
    # ------------------------------------------------------------------ #
    scenario_comparison: list[dict[str, Any]] = []
    for scen_id in ("SC1_PRIVILEGE_ESCALATION", "SC2_RECON_PERSISTENCE", "SC3_DEFENSE_EVASION"):
        scen_wins = eval_df[eval_df["scenario_id"] == scen_id]
        n_wins = len(scen_wins)
        instances = [x for x in scen_wins["attack_instance_id"].unique().tolist() if x]
        n_inst = len(instances)

        entry: dict[str, Any] = {
            "scenario_id": scen_id,
            "scenario_name": SCENARIO_DEFINITIONS[scen_id]["name"],
            "anomalous_windows": int(n_wins),
            "attack_instances": int(n_inst),
        }
        for m_key, _, flag_col in MODEL_KEYS:
            win_hits = int(scen_wins[flag_col].sum()) if n_wins > 0 else 0
            win_rec = float(win_hits) / max(n_wins, 1)

            inst_hits = 0
            for inst in instances:
                inst_rows = scen_wins[scen_wins["attack_instance_id"] == inst]
                if bool(inst_rows[flag_col].any()):
                    inst_hits += 1
            inst_rec = float(inst_hits) / max(n_inst, 1)

            entry[f"{m_key}_window_recall"] = round(win_rec, 4)
            entry[f"{m_key}_episode_recall"] = round(inst_rec, 4)
            entry[f"{m_key}_episodes_detected"] = f"{inst_hits}/{n_inst}"

        scenario_comparison.append(entry)

    # ------------------------------------------------------------------ #
    # 3. False Positives per Identity (strictly on normal windows y_true == 0)
    # ------------------------------------------------------------------ #
    normal_wins = eval_df[eval_df["is_anomaly"] == 0]
    fpr_by_identity: list[dict[str, Any]] = []
    for id_name, grp in normal_wins.groupby("identity_name"):
        n_norm = len(grp)
        row_out: dict[str, Any] = {
            "identity_name": str(id_name),
            "identity_type": str(grp["identity_type"].iloc[0]),
            "normal_windows": int(n_norm),
        }
        for m_key, _, flag_col in MODEL_KEYS:
            fp_cnt = int(grp[flag_col].sum())
            row_out[f"{m_key}_fp"] = fp_cnt
            row_out[f"{m_key}_fpr"] = round(float(fp_cnt) / max(n_norm, 1), 4)
        fpr_by_identity.append(row_out)

    fpr_by_identity.sort(key=lambda r: (r["isolation_forest_fp"], r["normal_windows"]), reverse=True)

    # ------------------------------------------------------------------ #
    # 4. Detection Latency (Δt in seconds per attack episode & scenario)
    # ------------------------------------------------------------------ #
    anom_labels = labels_df[labels_df["is_anomaly"] == 1].copy()
    inst_start_map: dict[str, pd.Timestamp] = {}
    for inst_id, lgrp in anom_labels.groupby("attack_instance_id"):
        if not inst_id:
            continue
        raw_start = str(lgrp["attack_start_time"].iloc[0])
        t_start = pd.Timestamp(raw_start) if raw_start else pd.to_datetime(lgrp["event_time"]).min()
        inst_start_map[str(inst_id)] = t_start

    latency_episodes: list[dict[str, Any]] = []
    for inst_id, t_start in sorted(inst_start_map.items()):
        inst_wins = eval_df[eval_df["attack_instance_id"] == inst_id].sort_values("window_start")
        if inst_wins.empty:
            continue
        scen_id = str(inst_wins["scenario_id"].iloc[0])
        ep_row: dict[str, Any] = {
            "attack_instance_id": inst_id,
            "scenario_id": scen_id,
            "identity_name": str(inst_wins["identity_name"].iloc[0]),
            "attack_start": t_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

        for m_key, _, flag_col in MODEL_KEYS:
            detected_wins = inst_wins[inst_wins[flag_col] == True]  # noqa: E712
            if detected_wins.empty:
                ep_row[f"{m_key}_detected"] = False
                ep_row[f"{m_key}_latency_sec"] = None
            else:
                first_w = detected_wins.iloc[0]
                wid = str(first_w["window_id"])
                if m_key == "baseline" and base_map.get(wid, {}).get("first_alert_time") is not None:
                    # Event-level rule triggers immediately on the matching CloudTrail event
                    t_det = base_map[wid]["first_alert_time"]
                elif m_key == "hybrid" and base_map.get(wid, {}).get("flagged") and base_map.get(wid, {}).get("first_alert_time") is not None:
                    t_det = base_map[wid]["first_alert_time"]
                else:
                    # Window-aggregated ML emits score at window boundary close
                    t_det = first_w["window_end"]
                delta_s = max(0.0, float((t_det - t_start).total_seconds()))
                ep_row[f"{m_key}_detected"] = True
                ep_row[f"{m_key}_latency_sec"] = round(delta_s, 1)

        latency_episodes.append(ep_row)

    # Aggregate mean/median latency per model & per scenario
    latency_df = pd.DataFrame(latency_episodes)
    latency_summary: dict[str, Any] = {}
    for m_key, _, _ in MODEL_KEYS:
        col = f"{m_key}_latency_sec"
        valid_vals = latency_df[col].dropna().astype(float)
        latency_summary[m_key] = {
            "detected_episodes": int(len(valid_vals)),
            "total_episodes": int(len(latency_df)),
            "mean_latency_sec": round(float(valid_vals.mean()), 1) if not valid_vals.empty else None,
            "median_latency_sec": round(float(valid_vals.median()), 1) if not valid_vals.empty else None,
            "by_scenario_mean_sec": {
                scen: (
                    round(float(sub[col].dropna().astype(float).mean()), 1)
                    if not sub[col].dropna().empty
                    else None
                )
                for scen, sub in latency_df.groupby("scenario_id")
            },
        }

    # ------------------------------------------------------------------ #
    # 5. Concrete Error Analysis (False Positives & False Negatives)
    # ------------------------------------------------------------------ #
    error_cases: list[dict[str, Any]] = []

    # Sample notable False Positives (e.g. Isolation Forest flagging legit admin/SRE/CICD)
    fp_rows = eval_df[
        (eval_df["is_anomaly"] == 0)
        & (eval_df["isolation_forest_flagged"] | eval_df["random_forest_flagged"] | eval_df["baseline_flagged"])
    ].sort_values("isolation_forest_score", ascending=False)

    for _, r in fp_rows.head(5).iterrows():
        models_wrong = [
            m for m, _, fc in MODEL_KEYS if bool(r[fc])
        ]
        error_cases.append(
            {
                "error_type": "FALSE_POSITIVE",
                "window_id": str(r["window_id"]),
                "identity_name": str(r["identity_name"]),
                "scenario_id": "NORMAL",
                "event_count": int(r["event_count"]),
                "sample_events": list(r["event_names"])[:6],
                "models_triggered": models_wrong,
                "scores": {
                    "baseline": float(r["baseline_score"]),
                    "isolation_forest": float(r["isolation_forest_score"]),
                    "random_forest": float(r["random_forest_score"]),
                },
                "diagnosis": (
                    "Activité légitime atypique (sprint de maintenance IAM admin, astreinte SRE de nuit "
                    "avec MFA ou rafale Terraform CI/CD) qui s'écarte statistiquement de la moyenne mais "
                    "respecte la politique de sécurité."
                ),
            }
        )

    # Sample notable False Negatives (missed by at least one primary approach)
    fn_rows = eval_df[
        (eval_df["is_anomaly"] == 1)
        & (~eval_df["baseline_flagged"] | ~eval_df["isolation_forest_flagged"] | ~eval_df["random_forest_flagged"])
    ]
    for _, r in fn_rows.head(6).iterrows():
        models_missed = [
            m for m, _, fc in MODEL_KEYS if not bool(r[fc])
        ]
        error_cases.append(
            {
                "error_type": "FALSE_NEGATIVE_PARTIAL",
                "window_id": str(r["window_id"]),
                "identity_name": str(r["identity_name"]),
                "scenario_id": str(r["scenario_id"]),
                "attack_instance_id": str(r["attack_instance_id"]),
                "event_count": int(r["event_count"]),
                "sample_events": list(r["event_names"])[:6],
                "models_missed": models_missed,
                "scores": {
                    "baseline": float(r["baseline_score"]),
                    "isolation_forest": float(r["isolation_forest_score"]),
                    "random_forest": float(r["random_forest_score"]),
                },
                "diagnosis": (
                    "Angle mort complémentaire : les règles statiques manquent la reconnaissance pure (List*/Get*) "
                    "ou l'escalade indirecte PassRole+Lambda sans joker '*', tandis qu'Isolation Forest manque "
                    "l'action furtive unitaire (1 seul appel malveillant de jour depuis une IP interne)."
                ),
            }
        )

    cloud_generalization_limits = [
        {
            "id": "LIM-01",
            "title": "Biais de distribution synthétique & bruit réel d'entreprise",
            "detail": (
                "Un compte AWS de production génère des dizaines de milliers d'appels automatisés "
                "(AWS Config, AutoScaling, EKS, pipelines Terraform/GitHub Actions, AWS SSO) dont la "
                "variance réelle dépasse largement celle d'un corpus de laboratoire, faisant exploser "
                "le taux de faux positifs d'Isolation Forest sans recalibrage continu."
            ),
        },
        {
            "id": "LIM-02",
            "title": "Dérive conceptuelle (Concept Drift) des rôles et équipes",
            "detail": (
                "En cloud réel, de nouveaux rôles IAM, comptes AWS Organizations et régions apparaissent "
                "chaque semaine. Un Random Forest supervisé entraîné sur une topologie figée perd rapidement "
                "en précision dès que les conventions de nommage ou les habitudes d'administration évoluent."
            ),
        },
        {
            "id": "LIM-03",
            "title": "Pénurie de vrais labels d'attaque & sur-apprentissage des scénarios",
            "detail": (
                "Le Random Forest obtient d'excellents scores sur les familles d'attaques présentes à "
                "l'entraînement, mais dans un vrai SOC cloud les compromissions IAM réelles sont rares "
                "(< 0.001% des fenêtres) et polymorphes (ex: abus ssm:SendCommand, glue:CreateDevEndpoint, "
                "cloudformation:CreateStack avec RoleARN), non couvertes par nos 3 scénarios."
            ),
        },
        {
            "id": "LIM-04",
            "title": "Évasion temporelle des fenêtres fixes (Low-and-Slow Splitting)",
            "detail": (
                "L'agrégation par fenêtre fixe de 15 minutes introduit un compromis : un attaquant patient "
                "espaçant ses appels ListUsers/PutRolePolicy d'un appel toutes les 20 minutes dilue le "
                "vecteur comportemental sous le seuil statistique d'Isolation Forest."
            ),
        },
        {
            "id": "LIM-05",
            "title": "Latence intrinsèque d'AWS CloudTrail",
            "detail": (
                "Même lorsqu'une règle a un délai algorithmique Δt ≈ 0s sur journal importé, AWS CloudTrail "
                "accuse en production un délai de livraison de 3 à 15 minutes dans LookupEvents / S3."
            ),
        },
    ]

    report = {
        "corpus_summary": {
            "eval_file": eval_json_path.name,
            "total_events": val_report.valid_records,
            "total_windows": int(len(eval_df)),
            "normal_windows": int((y_true == 0).sum()),
            "anomalous_windows": int((y_true == 1).sum()),
            "total_identities": int(eval_df["identity_name"].nunique()),
            "total_attack_episodes": int(len(inst_start_map)),
            "window_minutes": bundle.window_minutes,
            "alert_threshold": threshold,
        },
        "training_cv_diagnostics": bundle.cv_metrics,
        "rf_feature_importances": dict(
            sorted(bundle.rf_feature_importances.items(), key=lambda kv: kv[1], reverse=True)
        ),
        "global_metrics": global_metrics,
        "scenario_comparison": scenario_comparison,
        "fpr_by_identity": fpr_by_identity,
        "latency_summary": latency_summary,
        "latency_episodes": latency_episodes,
        "error_cases": error_cases,
        "cloud_generalization_limits": cloud_generalization_limits,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report
