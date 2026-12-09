"""Machine Learning anomaly & threat models (PROJET 13 — S5 & S6).

Implements and persists:
  1. Unsupervised `IsolationForest` (fit strictly on normal behavioral windows)
  2. Supervised `RandomForestClassifier` (fit on labeled training windows with
     balanced subsample weights and cross-validation diagnostics)
  3. Unified `SentinelEngine` producing full `AnalysisResponse` objects
     (chronology, per-user anomaly summary, 0-100 scores, investigation clues).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from sentinel.baseline_rules import evaluate_baseline_on_windows
from sentinel.config import (
    ARTIFACTS_DIR,
    CORPUS_DIR,
    DEFAULT_ALERT_THRESHOLD,
    DEFAULT_WINDOW_MINUTES,
    RANDOM_SEED,
)
from sentinel.features import (
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS_FR,
    aggregate_behavioral_windows,
    compute_identity_volume_baselines,
    events_to_dataframe,
)
from sentinel.schemas import (
    AnalysisResponse,
    InvestigationClue,
    NormalizedEventOut,
    TimelinePoint,
    UserAnomalySummary,
    WindowAnomalyOut,
)
from sentinel.validator import validate_cloudtrail_json


def map_window_labels(windows_df: pd.DataFrame, labels_df: pd.DataFrame) -> pd.DataFrame:
    """Attach ground-truth window labels from the external CSV sidecar (for training/eval only)."""
    ev_to_anom = dict(zip(labels_df["event_id"], labels_df["is_anomaly"].astype(int)))
    ev_to_scen = dict(zip(labels_df["event_id"], labels_df["scenario_id"].astype(str)))
    ev_to_inst = dict(zip(labels_df["event_id"], labels_df["attack_instance_id"].fillna("").astype(str)))

    win_anom: list[int] = []
    win_scen: list[str] = []
    win_inst: list[str] = []

    for eids in windows_df["event_ids"]:
        anom_flags = [ev_to_anom.get(eid, 0) for eid in eids]
        if any(f == 1 for f in anom_flags):
            win_anom.append(1)
            scens = [ev_to_scen.get(eid, "NORMAL") for eid in eids if ev_to_anom.get(eid, 0) == 1]
            insts = [ev_to_inst.get(eid, "") for eid in eids if ev_to_anom.get(eid, 0) == 1 and ev_to_inst.get(eid, "")]
            win_scen.append(scens[0] if scens else "UNKNOWN")
            win_inst.append(insts[0] if insts else "")
        else:
            win_anom.append(0)
            win_scen.append("NORMAL")
            win_inst.append("")

    enriched = windows_df.copy()
    enriched["is_anomaly"] = win_anom
    enriched["scenario_id"] = win_scen
    enriched["attack_instance_id"] = win_inst
    return enriched


@dataclass
class ModelBundle:
    scaler: StandardScaler
    isolation_forest: IsolationForest
    random_forest: RandomForestClassifier
    identity_baselines: dict[str, float]
    normal_means: dict[str, float]
    normal_stds: dict[str, float]
    if_calib_pos95: float
    if_calib_neg05: float
    rf_feature_importances: dict[str, float]
    cv_metrics: dict[str, float]
    window_minutes: int


def train_and_save_models(
    *,
    train_json_path: Path = CORPUS_DIR / "train_corpus.json",
    train_labels_path: Path = CORPUS_DIR / "train_labels.csv",
    artifacts_dir: Path = ARTIFACTS_DIR,
    window_minutes: int = DEFAULT_WINDOW_MINUTES,
) -> ModelBundle:
    """Train Isolation Forest (unsupervised on normal) & Random Forest (supervised) and save artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    raw_text = train_json_path.read_text(encoding="utf-8")
    records, _ = validate_cloudtrail_json(raw_text, source_name=train_json_path.name)
    labels_df = pd.read_csv(train_labels_path)

    events_df = events_to_dataframe(records, window_minutes=window_minutes)
    # First pass to identify normal windows and compute leak-free identity volume baselines
    initial_wins = aggregate_behavioral_windows(events_df, window_minutes=window_minutes)
    labeled_initial = map_window_labels(initial_wins, labels_df)
    normal_initial = labeled_initial[labeled_initial["is_anomaly"] == 0]
    identity_baselines = compute_identity_volume_baselines(normal_initial)

    # Recompute windows with fitted identity_baselines
    windows_df = aggregate_behavioral_windows(
        events_df, window_minutes=window_minutes, identity_baselines=identity_baselines
    )
    labeled_wins = map_window_labels(windows_df, labels_df)

    X_all = labeled_wins[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_all = labeled_wins["is_anomaly"].to_numpy(dtype=int)
    normal_mask = y_all == 0
    X_normal = X_all[normal_mask]

    # 1. Fit StandardScaler & IsolationForest STRICTLY on normal windows (true unsupervised novelty detection)
    scaler = StandardScaler()
    X_normal_scaled = scaler.fit_transform(X_normal)

    normal_means = {col: float(X_normal[:, idx].mean()) for idx, col in enumerate(FEATURE_COLUMNS)}
    normal_stds = {
        col: float(max(X_normal[:, idx].std(), 1e-3)) for idx, col in enumerate(FEATURE_COLUMNS)
    }

    iso_forest = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination=0.045,
        random_state=RANDOM_SEED,
    )
    iso_forest.fit(X_normal_scaled)

    # Calibrate IsolationForest decision_function so decision == 0.0 maps to score == 50.0
    all_dec = iso_forest.decision_function(scaler.transform(X_all))
    norm_dec = all_dec[normal_mask]
    anom_dec = all_dec[~normal_mask] if (~normal_mask).any() else np.array([-0.15])
    if_calib_pos95 = float(max(np.percentile(norm_dec, 95), 0.05))
    if_calib_neg05 = float(min(np.percentile(anom_dec, 10), -0.12))

    # 2. Fit RandomForestClassifier on labeled training windows (+ 5-fold Stratified CV diagnostics)
    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_proba = cross_val_predict(rf, X_all, y_all, cv=cv, method="predict_proba")[:, 1]
    oof_pred = (oof_proba >= 0.5).astype(int)
    cv_metrics = {
        "train_windows": int(len(y_all)),
        "train_anomalous_windows": int(y_all.sum()),
        "oof_precision": round(float(precision_score(y_all, oof_pred, zero_division=0)), 4),
        "oof_recall": round(float(recall_score(y_all, oof_pred, zero_division=0)), 4),
        "oof_f1": round(float(f1_score(y_all, oof_pred, zero_division=0)), 4),
        "oof_roc_auc": round(float(roc_auc_score(y_all, oof_proba)), 4),
    }

    rf.fit(X_all, y_all)
    rf_importances = {
        col: round(float(imp), 5)
        for col, imp in zip(FEATURE_COLUMNS, rf.feature_importances_)
    }

    bundle = ModelBundle(
        scaler=scaler,
        isolation_forest=iso_forest,
        random_forest=rf,
        identity_baselines=identity_baselines,
        normal_means=normal_means,
        normal_stds=normal_stds,
        if_calib_pos95=if_calib_pos95,
        if_calib_neg05=if_calib_neg05,
        rf_feature_importances=rf_importances,
        cv_metrics=cv_metrics,
        window_minutes=window_minutes,
    )
    joblib.dump(bundle, artifacts_dir / "sentinel_models.joblib")
    (artifacts_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "feature_columns": FEATURE_COLUMNS,
                "rf_feature_importances": dict(
                    sorted(rf_importances.items(), key=lambda kv: kv[1], reverse=True)
                ),
                "cv_metrics": cv_metrics,
                "identity_baselines": identity_baselines,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return bundle


def load_or_train_models(artifacts_dir: Path = ARTIFACTS_DIR) -> ModelBundle:
    target = artifacts_dir / "sentinel_models.joblib"
    if target.exists():
        return joblib.load(target)
    return train_and_save_models(artifacts_dir=artifacts_dir)


def _calibrate_if_scores(decision_vals: np.ndarray, pos95: float, neg05: float) -> np.ndarray:
    """Piecewise-linear calibration mapping decision == 0.0 -> 50.0 (exact IF outlier threshold)."""
    scores = np.zeros_like(decision_vals, dtype=float)
    pos_mask = decision_vals >= 0.0
    # Inliers: [pos95 .. 0.0] -> [0.0 .. 50.0]
    scores[pos_mask] = 50.0 * (1.0 - np.clip(decision_vals[pos_mask] / max(pos95, 1e-4), 0.0, 1.0))
    # Outliers: [0.0 .. neg05] -> [50.0 .. 100.0]
    neg_span = max(abs(neg05), 1e-4)
    scores[~pos_mask] = 50.0 + 50.0 * np.clip(np.abs(decision_vals[~pos_mask]) / neg_span, 0.0, 1.0)
    return np.round(np.clip(scores, 0.0, 100.0), 2)


def _severity_from_score(score: float, threshold: float) -> str:
    if score >= 82.0:
        return "critical"
    if score >= 66.0:
        return "high"
    if score >= threshold:
        return "medium"
    return "low"


class SentinelEngine:
    """End-to-end CloudTrail Sentinel scoring & investigation engine (S3 + S4 + S5 + S6)."""

    def __init__(self, bundle: ModelBundle | None = None) -> None:
        self.bundle = bundle or load_or_train_models()

    def score_windows_dataframe(
        self,
        events_df: pd.DataFrame,
        *,
        window_minutes: int | None = None,
        threshold: float = DEFAULT_ALERT_THRESHOLD,
    ) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
        """Compute behavioral features + Baseline, Isolation Forest & Random Forest scores."""
        win_min = window_minutes or self.bundle.window_minutes
        windows_df = aggregate_behavioral_windows(
            events_df,
            window_minutes=win_min,
            identity_baselines=self.bundle.identity_baselines,
        )
        if windows_df.empty:
            return windows_df, {}

        baseline_map = evaluate_baseline_on_windows(events_df, windows_df, threshold=threshold)

        X = windows_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        X_scaled = self.bundle.scaler.transform(X)

        if_dec = self.bundle.isolation_forest.decision_function(X_scaled)
        if_scores = _calibrate_if_scores(
            if_dec, self.bundle.if_calib_pos95, self.bundle.if_calib_neg05
        )
        # Exact consistency with IsolationForest outlier boundary (decision < 0 <=> score > 50)
        if_flags = if_dec < 0.0 if abs(threshold - 50.0) < 1e-6 else (if_scores >= threshold)

        rf_scores = np.round(100.0 * self.bundle.random_forest.predict_proba(X)[:, 1], 2)
        rf_flags = rf_scores >= threshold

        base_scores = np.array([baseline_map[wid]["score"] for wid in windows_df["window_id"]], dtype=float)
        base_flags = np.array([baseline_map[wid]["flagged"] for wid in windows_df["window_id"]], dtype=bool)

        weighted = 0.25 * base_scores + 0.30 * if_scores + 0.45 * rf_scores
        hybrid_scores = np.round(
            np.maximum.reduce([base_scores, 0.85 * rf_scores + 0.15 * if_scores, weighted]), 2
        )
        hybrid_flags = (hybrid_scores >= threshold) | base_flags | rf_flags

        scored = windows_df.copy()
        scored["baseline_score"] = base_scores
        scored["isolation_forest_score"] = if_scores
        scored["random_forest_score"] = rf_scores
        scored["hybrid_score"] = hybrid_scores
        scored["baseline_flagged"] = base_flags
        scored["isolation_forest_flagged"] = if_flags
        scored["random_forest_flagged"] = rf_flags
        scored["hybrid_flagged"] = hybrid_flags
        return scored, baseline_map

    def _ml_clues_for_window(
        self,
        wrow: pd.Series,
        *,
        if_flagged: bool,
        rf_flagged: bool,
    ) -> list[InvestigationClue]:
        clues: list[InvestigationClue] = []
        eids = list(wrow["event_ids"])[:8]

        # Compute standardized positive deviations vs normal historical profile
        z_devs: list[tuple[str, float, float, float]] = []
        for col in FEATURE_COLUMNS:
            val = float(wrow[col])
            mean = self.bundle.normal_means[col]
            std = self.bundle.normal_stds[col]
            z = (val - mean) / std
            if val > 0.0 and z > 1.2:
                z_devs.append((col, val, mean, z))

        if if_flagged:
            top_if = sorted(z_devs, key=lambda t: t[3], reverse=True)[:2]
            for col, val, mean, z in top_if:
                clues.append(
                    InvestigationClue(
                        source="isolation_forest",
                        code=f"IF_{col.upper()}",
                        title=f"Anomalie statistique : {FEATURE_DESCRIPTIONS_FR[col]}",
                        detail=(
                            f"Valeur observée = {val:.2f} contre une moyenne normale de {mean:.2f} "
                            f"(écart +{z:.1f}σ détecté par Isolation Forest)."
                        ),
                        impact_score=round(min(100.0, float(wrow["isolation_forest_score"])), 1),
                        related_event_ids=eids,
                    )
                )

        if rf_flagged:
            rf_ranked = sorted(
                z_devs,
                key=lambda t: self.bundle.rf_feature_importances.get(t[0], 0.01) * max(t[3], 0.5),
                reverse=True,
            )[:2]
            for col, val, mean, _ in rf_ranked:
                imp_pct = 100.0 * self.bundle.rf_feature_importances.get(col, 0.0)
                clues.append(
                    InvestigationClue(
                        source="random_forest",
                        code=f"RF_{col.upper()}",
                        title=f"Indicateur supervisé clé : {FEATURE_DESCRIPTIONS_FR[col]}",
                        detail=(
                            f"{col}={val:.2f} (référence normale {mean:.2f} ; poids du critère dans "
                            f"la Random Forest : {imp_pct:.1f}%)."
                        ),
                        impact_score=round(min(100.0, float(wrow["random_forest_score"])), 1),
                        related_event_ids=eids,
                    )
                )

        return clues

    def analyze_payload(
        self,
        payload: str | bytes | dict[str, Any] | list[Any],
        *,
        source_name: str = "input.json",
        window_minutes: int | None = None,
        threshold: float = DEFAULT_ALERT_THRESHOLD,
    ) -> AnalysisResponse:
        """Validate raw CloudTrail JSON, aggregate windows, score all 3 models, and build response."""
        win_min = window_minutes or self.bundle.window_minutes
        records, val_report = validate_cloudtrail_json(payload, source_name=source_name)
        if not records:
            return AnalysisResponse(
                validation=val_report,
                window_minutes=win_min,
                alert_threshold=threshold,
                total_events=0,
                total_identities=0,
                total_windows=0,
                flagged_windows_by_model={
                    "baseline": 0,
                    "isolation_forest": 0,
                    "random_forest": 0,
                    "hybrid": 0,
                },
                anomalous_users_count=0,
                users=[],
                windows=[],
                timeline=[],
                events=[],
            )

        events_df = events_to_dataframe(records, window_minutes=win_min)
        scored_df, base_map = self.score_windows_dataframe(
            events_df, window_minutes=win_min, threshold=threshold
        )

        windows_out: list[WindowAnomalyOut] = []
        timeline_out: list[TimelinePoint] = []
        clues_by_user: dict[str, list[InvestigationClue]] = {}
        rules_by_user: dict[str, set[str]] = {}

        for _, wrow in scored_df.iterrows():
            wid = str(wrow["window_id"])
            uname = str(wrow["identity_name"])
            b_info = base_map[wid]

            all_clues: list[InvestigationClue] = list(b_info["clues"])
            all_clues.extend(
                self._ml_clues_for_window(
                    wrow,
                    if_flagged=bool(wrow["isolation_forest_flagged"]),
                    rf_flagged=bool(wrow["random_forest_flagged"]),
                )
            )
            all_clues.sort(key=lambda c: c.impact_score, reverse=True)

            clues_by_user.setdefault(uname, []).extend(all_clues)
            rules_by_user.setdefault(uname, set()).update(b_info["rules"])

            sev = _severity_from_score(float(wrow["hybrid_score"]), threshold)
            feat_dict = {col: round(float(wrow[col]), 4) for col in FEATURE_COLUMNS}

            windows_out.append(
                WindowAnomalyOut(
                    window_id=wid,
                    identity_name=uname,
                    identity_arn=str(wrow["identity_arn"]),
                    identity_type=str(wrow["identity_type"]),
                    window_start=wrow["window_start"].to_pydatetime(),
                    window_end=wrow["window_end"].to_pydatetime(),
                    event_count=int(wrow["event_count"]),
                    event_ids=list(wrow["event_ids"]),
                    event_names=list(wrow["event_names"]),
                    baseline_score=float(wrow["baseline_score"]),
                    isolation_forest_score=float(wrow["isolation_forest_score"]),
                    random_forest_score=float(wrow["random_forest_score"]),
                    hybrid_score=float(wrow["hybrid_score"]),
                    baseline_flagged=bool(wrow["baseline_flagged"]),
                    isolation_forest_flagged=bool(wrow["isolation_forest_flagged"]),
                    random_forest_flagged=bool(wrow["random_forest_flagged"]),
                    hybrid_flagged=bool(wrow["hybrid_flagged"]),
                    severity=sev,  # type: ignore[arg-type]
                    triggered_rules=list(b_info["rules"]),
                    features=feat_dict,
                    clues=all_clues,
                )
            )

            top_reason = all_clues[0].title if all_clues else "Activité conforme au profil habituel"
            timeline_out.append(
                TimelinePoint(
                    window_start=wrow["window_start"].to_pydatetime(),
                    identity_name=uname,
                    event_count=int(wrow["event_count"]),
                    baseline_score=float(wrow["baseline_score"]),
                    isolation_forest_score=float(wrow["isolation_forest_score"]),
                    random_forest_score=float(wrow["random_forest_score"]),
                    hybrid_score=float(wrow["hybrid_score"]),
                    is_anomalous=bool(wrow["hybrid_flagged"]),
                    top_reason=top_reason,
                )
            )

        # Build per-user summary sorted by highest anomaly score
        users_out: list[UserAnomalySummary] = []
        for uname, u_wins in scored_df.groupby("identity_name"):
            u_events = events_df[events_df["identity_name"] == uname]
            max_hyb = float(u_wins["hybrid_score"].max())
            anom_win_count = int(u_wins["hybrid_flagged"].sum())
            is_anom = anom_win_count > 0

            # Deduplicate top clues by code for cleaner user card
            seen_codes: set[str] = set()
            dedup_clues: list[InvestigationClue] = []
            for cl in sorted(clues_by_user.get(str(uname), []), key=lambda x: x.impact_score, reverse=True):
                if cl.code not in seen_codes:
                    seen_codes.add(cl.code)
                    dedup_clues.append(cl)

            u_sev = "normal" if not is_anom else _severity_from_score(max_hyb, threshold)
            users_out.append(
                UserAnomalySummary(
                    identity_name=str(uname),
                    identity_arn=str(u_wins["identity_arn"].iloc[0]),
                    identity_type=str(u_wins["identity_type"].iloc[0]),
                    total_events=int(len(u_events)),
                    total_windows=int(len(u_wins)),
                    anomalous_windows=anom_win_count,
                    max_baseline_score=float(u_wins["baseline_score"].max()),
                    max_isolation_forest_score=float(u_wins["isolation_forest_score"].max()),
                    max_random_forest_score=float(u_wins["random_forest_score"].max()),
                    max_hybrid_score=max_hyb,
                    is_anomalous=is_anom,
                    severity=u_sev,  # type: ignore[arg-type]
                    first_seen=u_events["event_time"].min().to_pydatetime(),
                    last_seen=u_events["event_time"].max().to_pydatetime(),
                    distinct_ips=sorted(u_events["source_ip"].unique().tolist()),
                    triggered_rules=sorted(rules_by_user.get(str(uname), set())),
                    top_clues=dedup_clues[:6],
                )
            )

        users_out.sort(key=lambda u: (u.is_anomalous, u.max_hybrid_score, u.total_events), reverse=True)

        events_out = [
            NormalizedEventOut(
                event_id=str(erow["event_id"]),
                event_time=erow["event_time"].to_pydatetime(),
                identity_name=str(erow["identity_name"]),
                identity_arn=str(erow["identity_arn"]),
                identity_type=str(erow["identity_type"]),
                event_source=str(erow["event_source"]),
                event_name=str(erow["event_name"]),
                aws_region=str(erow["aws_region"]),
                source_ip=str(erow["source_ip"]),
                user_agent=str(erow["user_agent"]),
                mfa_used=bool(erow["mfa_used"]),
                is_error=bool(erow["is_error"]),
                error_code=str(erow["error_code"]) if pd.notna(erow["error_code"]) and erow["error_code"] else None,
                target_entity=str(erow["target_entity"]) if pd.notna(erow["target_entity"]) and erow["target_entity"] else None,
                window_start=erow["window_start"].to_pydatetime(),
                window_id=str(erow["window_id"]),
                raw_summary=str(erow["raw_summary"]),
            )
            for _, erow in events_df.iterrows()
        ]

        flagged_counts = {
            "baseline": int(scored_df["baseline_flagged"].sum()),
            "isolation_forest": int(scored_df["isolation_forest_flagged"].sum()),
            "random_forest": int(scored_df["random_forest_flagged"].sum()),
            "hybrid": int(scored_df["hybrid_flagged"].sum()),
        }

        return AnalysisResponse(
            validation=val_report,
            window_minutes=win_min,
            alert_threshold=threshold,
            total_events=len(events_out),
            total_identities=len(users_out),
            total_windows=len(windows_out),
            flagged_windows_by_model=flagged_counts,
            anomalous_users_count=sum(1 for u in users_out if u.is_anomalous),
            users=users_out,
            windows=windows_out,
            timeline=timeline_out,
            events=events_out,
        )
