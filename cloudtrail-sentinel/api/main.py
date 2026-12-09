"""FastAPI Ingestion, Validation & Multi-Model Scoring API (PROJET 13 — S6).

Exposes:
  - GET  /api/health                : Service & loaded ML models status
  - POST /api/validate              : Strict Pydantic v2 validation of CloudTrail JSON
  - POST /api/analyze               : Stateless analysis (JSON body -> timeline, users, clues)
  - POST /api/analyze/upload        : Stateless file upload (.json / .jsonl) analysis
  - GET  /api/demos                 : List built-in Soutenance scenarios (S9)
  - GET  /api/session/state         : Current cumulative Soutenance stream analysis
  - POST /api/session/reset         : Clear cumulative Soutenance stream
  - POST /api/session/ingest        : Append CloudTrail JSON events to cumulative stream
  - POST /api/session/demo/{demo_id}: Append a built-in Soutenance dataset to stream
  - GET  /api/evaluation            : Held-out S8 benchmark (Recall/scenario, FPR/identity, Latency)
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from sentinel.config import (
    ARTIFACTS_DIR,
    DEFAULT_ALERT_THRESHOLD,
    DEFAULT_WINDOW_MINUTES,
    SOUTENANCE_DIR,
)
from sentinel.evaluation import run_full_evaluation
from sentinel.ml_models import SentinelEngine, load_or_train_models
from sentinel.schemas import AnalysisResponse, ValidationReport
from sentinel.validator import CloudTrailFormatError, validate_cloudtrail_json

app = FastAPI(
    title="CloudTrail Sentinel API — PROJET 13",
    description=(
        "API FastAPI d'ingestion, validation Pydantic, extraction comportementale pandas "
        "et détection d'anomalies IAM hybride (Règles heuristiques + Isolation Forest + Random Forest)."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEMO_CATALOG: dict[str, dict[str, str]] = {
    "normal": {
        "file": "00_normal_activity.json",
        "title": "Étape 1 Soutenance — Activité Normale d'Entreprise",
        "description": "95 événements légitimes (devs, admin IAM cadrée, SRE MFA, CI/CD Terraform, auditeur).",
    },
    "sc1_escalation": {
        "file": "01_sc1_privilege_escalation.json",
        "title": "Étape 2 Soutenance — Scénario 1 : Escalade de Privilèges IAM",
        "description": "bob.dupont (session compromise hors heures, IP externe) attache AdministratorAccess et injecte une politique inline Action:'*'.",
    },
    "sc2_recon": {
        "file": "02_sc2_recon_persistence.json",
        "title": "Scénario 2 — Reconnaissance IAM & Persistance par Clés",
        "description": "claire.benali subit une énumération massive (List*/Get* + AccessDenied) suivie 17 min plus tard de CreateAccessKey sur autrui.",
    },
    "sc3_evasion": {
        "file": "03_sc3_defense_evasion.json",
        "title": "Scénario 3 — Brute-Force, Sabotage CloudTrail & Backdoor Externe",
        "description": "emma.rossi : échecs ConsoleLogin -> connexion sans MFA -> StopLogging -> UpdateAssumeRolePolicy vers compte externe.",
    },
    "mixed_full": {
        "file": "04_mixed_soutenance_full.json",
        "title": "Journée Complète Mixte (Normal + 3 Scénarios)",
        "description": "147 événements combinant le bruit normal d'entreprise et les 3 scénarios d'attaque IAM.",
    },
}


class RawJsonPayload(BaseModel):
    payload: dict[str, Any] | list[Any] | str = Field(
        ..., description="Objet CloudTrail JSON ({'Records': [...]}) ou chaîne JSON/JSONL."
    )
    source_name: str = Field(default="api_input.json")
    window_minutes: int = Field(default=DEFAULT_WINDOW_MINUTES, ge=1, le=120)
    threshold: float = Field(default=DEFAULT_ALERT_THRESHOLD, ge=1.0, le=99.0)


class _SessionStore:
    """In-memory cumulative event stream for interactive S9 Soutenance workflow."""

    def __init__(self) -> None:
        self.engine: SentinelEngine | None = None
        self.raw_records: list[dict[str, Any]] = []
        self.loaded_sources: list[str] = []

    def get_engine(self) -> SentinelEngine:
        if self.engine is None:
            self.engine = SentinelEngine(load_or_train_models())
        return self.engine

    def reset(self) -> None:
        self.raw_records.clear()
        self.loaded_sources.clear()

    def append_payload(self, payload: Any, source_name: str) -> ValidationReport:
        records, report = validate_cloudtrail_json(payload, source_name=source_name)
        existing_ids = {r["eventID"] for r in self.raw_records}
        added = 0
        for rec in records:
            dumped = rec.model_dump(mode="json")
            if dumped["eventID"] not in existing_ids:
                existing_ids.add(dumped["eventID"])
                self.raw_records.append(dumped)
                added += 1
        if added > 0 or source_name not in self.loaded_sources:
            self.loaded_sources.append(f"{source_name} (+{added})")
        return report


STORE = _SessionStore()


@app.get("/api/health")
def health() -> dict[str, Any]:
    engine = STORE.get_engine()
    return {
        "status": "ok",
        "project": "PROJET 13 — CloudTrail Sentinel",
        "version": "2.0.0",
        "models_loaded": ["baseline_heuristic_rules", "isolation_forest", "random_forest"],
        "window_minutes": engine.bundle.window_minutes,
        "feature_count": len(engine.bundle.rf_feature_importances),
        "session_events_count": len(STORE.raw_records),
        "session_sources": STORE.loaded_sources,
    }


@app.get("/api/demos")
def list_demos() -> list[dict[str, Any]]:
    out = []
    for demo_id, meta in DEMO_CATALOG.items():
        fpath = SOUTENANCE_DIR / meta["file"]
        out.append(
            {
                "demo_id": demo_id,
                "title": meta["title"],
                "description": meta["description"],
                "file": meta["file"],
                "available": fpath.exists(),
            }
        )
    return out


@app.post("/api/validate", response_model=ValidationReport)
def validate_endpoint(body: RawJsonPayload) -> ValidationReport:
    try:
        _, report = validate_cloudtrail_json(body.payload, source_name=body.source_name)
        return report
    except CloudTrailFormatError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/analyze", response_model=AnalysisResponse)
def analyze_endpoint(body: RawJsonPayload) -> AnalysisResponse:
    engine = STORE.get_engine()
    try:
        return engine.analyze_payload(
            body.payload,
            source_name=body.source_name,
            window_minutes=body.window_minutes,
            threshold=body.threshold,
        )
    except CloudTrailFormatError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/analyze/upload", response_model=AnalysisResponse)
async def analyze_upload(
    file: UploadFile = File(...),
    window_minutes: int = Query(DEFAULT_WINDOW_MINUTES, ge=1, le=120),
    threshold: float = Query(DEFAULT_ALERT_THRESHOLD, ge=1.0, le=99.0),
) -> AnalysisResponse:
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Fichier supérieur à la limite de 25 Mo.")
    engine = STORE.get_engine()
    try:
        return engine.analyze_payload(
            content,
            source_name=file.filename or "upload.json",
            window_minutes=window_minutes,
            threshold=threshold,
        )
    except CloudTrailFormatError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/session/reset")
def reset_session() -> dict[str, Any]:
    STORE.reset()
    return {"status": "reset", "session_events_count": 0, "sources": []}


@app.post("/api/session/ingest", response_model=AnalysisResponse)
def session_ingest(body: RawJsonPayload) -> AnalysisResponse:
    engine = STORE.get_engine()
    try:
        last_val = STORE.append_payload(body.payload, source_name=body.source_name)
    except CloudTrailFormatError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    resp = engine.analyze_payload(
        {"Records": STORE.raw_records},
        source_name=" + ".join(STORE.loaded_sources) or body.source_name,
        window_minutes=body.window_minutes,
        threshold=body.threshold,
    )
    # Surface validation details of the latest ingested batch
    resp.validation = last_val
    return resp


@app.post("/api/session/demo/{demo_id}", response_model=AnalysisResponse)
def session_load_demo(
    demo_id: str,
    append: bool = Query(True, description="Ajouter au flux courant (True) ou remplacer (False)."),
    window_minutes: int = Query(DEFAULT_WINDOW_MINUTES, ge=1, le=120),
    threshold: float = Query(DEFAULT_ALERT_THRESHOLD, ge=1.0, le=99.0),
) -> AnalysisResponse:
    if demo_id not in DEMO_CATALOG:
        raise HTTPException(status_code=404, detail=f"Scénario inconnu : {demo_id}")
    fpath = SOUTENANCE_DIR / DEMO_CATALOG[demo_id]["file"]
    if not fpath.exists():
        raise HTTPException(status_code=404, detail=f"Fichier introuvable : {fpath.name}")

    if not append:
        STORE.reset()

    raw_text = fpath.read_text(encoding="utf-8")
    last_val = STORE.append_payload(raw_text, source_name=fpath.name)
    engine = STORE.get_engine()
    resp = engine.analyze_payload(
        {"Records": STORE.raw_records},
        source_name=" + ".join(STORE.loaded_sources),
        window_minutes=window_minutes,
        threshold=threshold,
    )
    resp.validation = last_val
    return resp


@app.get("/api/session/state", response_model=AnalysisResponse)
def session_state(
    window_minutes: int = Query(DEFAULT_WINDOW_MINUTES, ge=1, le=120),
    threshold: float = Query(DEFAULT_ALERT_THRESHOLD, ge=1.0, le=99.0),
) -> AnalysisResponse:
    engine = STORE.get_engine()
    if not STORE.raw_records:
        return AnalysisResponse(
            validation=ValidationReport(
                source_name="empty",
                total_raw_records=0,
                valid_records=0,
                duplicate_records=0,
                rejected_records=0,
                errors=[],
            ),
            window_minutes=window_minutes,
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
    return engine.analyze_payload(
        {"Records": STORE.raw_records},
        source_name=" + ".join(STORE.loaded_sources),
        window_minutes=window_minutes,
        threshold=threshold,
    )


@app.get("/api/evaluation")
def get_evaluation_report() -> dict[str, Any]:
    report_path = ARTIFACTS_DIR / "evaluation_report.json"
    if report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    return run_full_evaluation(artifacts_dir=ARTIFACTS_DIR)
