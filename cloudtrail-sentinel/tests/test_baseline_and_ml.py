"""Tests for S3 Baseline Rules, S5 Isolation Forest & Random Forest, and Investigation Clues."""

from __future__ import annotations

from sentinel.config import SOUTENANCE_DIR
from sentinel.ml_models import SentinelEngine, load_or_train_models


def test_normal_activity_produces_zero_baseline_and_rf_alerts():
    engine = SentinelEngine(load_or_train_models())
    raw_norm = (SOUTENANCE_DIR / "00_normal_activity.json").read_text(encoding="utf-8")
    res = engine.analyze_payload(raw_norm, source_name="00_normal_activity.json")

    assert res.total_events > 50
    assert res.flagged_windows_by_model["baseline"] == 0
    assert res.flagged_windows_by_model["random_forest"] == 0


def test_sc1_privilege_escalation_triggers_all_three_models_and_clues():
    engine = SentinelEngine(load_or_train_models())
    raw_sc1 = (SOUTENANCE_DIR / "01_sc1_privilege_escalation.json").read_text(encoding="utf-8")
    res = engine.analyze_payload(raw_sc1, source_name="01_sc1_privilege_escalation.json")

    assert res.anomalous_users_count == 1
    bob = next(u for u in res.users if u.identity_name == "bob.dupont")
    assert bob.is_anomalous is True
    assert bob.max_baseline_score >= 70.0
    assert bob.max_isolation_forest_score >= 50.0
    assert bob.max_random_forest_score >= 70.0
    assert len(bob.top_clues) >= 2
    sources = {c.source for c in bob.top_clues}
    assert "baseline_rule" in sources


def test_sc2_recon_window_is_caught_early_by_ml_before_persistence():
    engine = SentinelEngine(load_or_train_models())
    raw_sc2 = (SOUTENANCE_DIR / "02_sc2_recon_persistence.json").read_text(encoding="utf-8")
    res = engine.analyze_payload(raw_sc2, source_name="02_sc2_recon_persistence.json")

    assert len(res.windows) == 2
    w_recon, w_persist = res.windows[0], res.windows[1]
    # Window 1 is pure reconnaissance: static write rules do not fire, ML catches the burst!
    assert w_recon.baseline_flagged is False
    assert w_recon.isolation_forest_flagged is True
    assert w_recon.random_forest_flagged is True
    # Window 2 is cross-user CreateAccessKey persistence: both Baseline & ML fire!
    assert w_persist.baseline_flagged is True
    assert w_persist.random_forest_flagged is True


def test_sc3_defense_evasion_triggers_critical_severity():
    engine = SentinelEngine(load_or_train_models())
    raw_sc3 = (SOUTENANCE_DIR / "03_sc3_defense_evasion.json").read_text(encoding="utf-8")
    res = engine.analyze_payload(raw_sc3, source_name="03_sc3_defense_evasion.json")

    emma = next(u for u in res.users if u.identity_name == "emma.rossi")
    assert emma.severity == "critical"
    assert "R06_CLOUDTRAIL_TAMPER" in emma.triggered_rules
    assert "R05_EXTERNAL_TRUST" in emma.triggered_rules
