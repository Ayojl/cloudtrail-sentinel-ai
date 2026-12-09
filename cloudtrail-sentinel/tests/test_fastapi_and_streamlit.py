"""End-to-end tests for FastAPI endpoints (S6) and Streamlit Dashboard (S7/S9)."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app

client = TestClient(app)
DASHBOARD_FILE = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def test_fastapi_health_and_demos():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert "isolation_forest" in r.json()["models_loaded"]

    demos = client.get("/api/demos").json()
    assert len(demos) == 5
    assert all(d["available"] for d in demos)


def test_soutenance_two_step_workflow_via_fastapi():
    # Reset session
    assert client.post("/api/session/reset").status_code == 200

    # Step 1: Import Normal Activity -> 0 false alerts on Baseline / RF / Hybrid
    r1 = client.post("/api/session/demo/normal", params={"append": False})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["total_events"] == 95
    assert d1["anomalous_users_count"] == 0

    # Step 2: Append Simulated Privilege Escalation Sequence -> bob.dupont flagged CRITICAL!
    r2 = client.post("/api/session/demo/sc1_escalation", params={"append": True})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["total_events"] > d1["total_events"]
    assert d2["anomalous_users_count"] == 1
    top_user = d2["users"][0]
    assert top_user["identity_name"] == "bob.dupont"
    assert top_user["is_anomalous"] is True
    assert top_user["severity"] == "critical"


def test_fastapi_rejects_malformed_json_cleanly():
    r = client.post("/api/validate", json={"payload": "{broken json"})
    assert r.status_code == 422


def test_fastapi_evaluation_endpoint():
    r = client.get("/api/evaluation")
    assert r.status_code == 200
    assert "scenario_comparison" in r.json()


def test_streamlit_dashboard_renders_and_executes_soutenance_buttons():
    at = AppTest.from_file(DASHBOARD_FILE, default_timeout=30)
    at.run()
    assert not at.exception

    # Click Button 1: Import Normal Activity
    btn1 = next(b for b in at.sidebar.button if "Activité Normale" in b.label)
    btn1.click().run()
    assert not at.exception

    # Click Button 2: Inject Privilege Escalation (SC1)
    btn2 = next(b for b in at.sidebar.button if "Escalade Privilèges" in b.label)
    btn2.click().run()
    assert not at.exception
