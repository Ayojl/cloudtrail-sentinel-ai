"""Full pipeline tests covering dataset generation, ML training, evaluation & API upload."""

from __future__ import annotations

import json
from fastapi.testclient import TestClient

from api.main import app
from sentinel.config import SOUTENANCE_DIR
from sentinel.evaluation import run_full_evaluation
from sentinel.ml_models import train_and_save_models
from sentinel.scenarios import generate_all_datasets

client = TestClient(app)


def test_full_pipeline_generate_train_and_evaluate(tmp_path):
    corpus = tmp_path / "corpus"
    sout = tmp_path / "soutenance"
    arts = tmp_path / "artifacts"

    stats = generate_all_datasets(corpus_dir=corpus, soutenance_dir=sout)
    assert stats["train_events"] > 1000
    assert stats["eval_events"] > 900

    bundle = train_and_save_models(
        train_json_path=corpus / "train_corpus.json",
        train_labels_path=corpus / "train_labels.csv",
        artifacts_dir=arts,
    )
    assert bundle.cv_metrics["oof_roc_auc"] > 0.90

    eval_rep = run_full_evaluation(
        eval_json_path=corpus / "eval_corpus.json",
        eval_labels_path=corpus / "eval_labels.csv",
        artifacts_dir=arts,
    )
    assert eval_rep["corpus_summary"]["total_attack_episodes"] == 12
    assert (arts / "evaluation_report.json").exists()


def test_api_stateless_analyze_upload_and_session_ingest():
    sample_path = SOUTENANCE_DIR / "01_sc1_privilege_escalation.json"
    raw_bytes = sample_path.read_bytes()

    # Multipart upload
    r_up = client.post(
        "/api/analyze/upload",
        files={"file": ("01_sc1.json", raw_bytes, "application/json")},
    )
    assert r_up.status_code == 200
    assert r_up.json()["anomalous_users_count"] == 1

    # Stateless JSON body analyze
    r_an = client.post(
        "/api/analyze",
        json={"payload": json.loads(raw_bytes.decode("utf-8")), "source_name": "body.json"},
    )
    assert r_an.status_code == 200
    assert r_an.json()["total_events"] == r_up.json()["total_events"]

    # Session reset -> empty state -> custom ingest -> non-empty state
    client.post("/api/session/reset")
    empty_state = client.get("/api/session/state").json()
    assert empty_state["total_events"] == 0

    r_ing = client.post(
        "/api/session/ingest",
        json={"payload": raw_bytes.decode("utf-8"), "source_name": "custom_ingest.json"},
    )
    assert r_ing.status_code == 200
    active_state = client.get("/api/session/state").json()
    assert active_state["total_events"] > 0
