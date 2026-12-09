"""Tests for S8 Evaluation Report: Recall/scenario, FPR/identity, Latency, and Cloud limits."""

from __future__ import annotations

import json
from sentinel.config import ARTIFACTS_DIR
from sentinel.evaluation import run_full_evaluation


def test_evaluation_report_contains_all_required_s8_metrics():
    path = ARTIFACTS_DIR / "evaluation_report.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else run_full_evaluation()

    # 1. Global metrics across all 3 approaches + hybrid
    gm = report["global_metrics"]
    for key in ("baseline", "isolation_forest", "random_forest", "hybrid"):
        assert key in gm
        assert 0.0 <= gm[key]["recall"] <= 1.0
        assert 0.0 <= gm[key]["fpr"] <= 1.0
        assert gm[key]["roc_auc"] >= 0.75

    # Verify authentic complementary trade-offs on held-out corpus
    assert gm["isolation_forest"]["recall"] > gm["baseline"]["recall"]
    assert gm["baseline"]["fpr"] <= gm["isolation_forest"]["fpr"]

    # 2. Scenario comparison covers all 3 suspicious IAM scenarios
    scen_ids = {s["scenario_id"] for s in report["scenario_comparison"]}
    assert scen_ids == {
        "SC1_PRIVILEGE_ESCALATION",
        "SC2_RECON_PERSISTENCE",
        "SC3_DEFENSE_EVASION",
    }

    # 3. FPR per identity covers all 8 enterprise identities
    assert len(report["fpr_by_identity"]) == 8

    # 4. Detection latency Δt in seconds is computed per episode and scenario
    lat = report["latency_summary"]
    assert lat["isolation_forest"]["by_scenario_mean_sec"]["SC2_RECON_PERSISTENCE"] < lat["baseline"]["by_scenario_mean_sec"]["SC2_RECON_PERSISTENCE"]

    # 5. Mandatory critical discussion on simulated data vs cloud generalization
    assert len(report["cloud_generalization_limits"]) >= 4
    assert len(report["error_cases"]) >= 3
