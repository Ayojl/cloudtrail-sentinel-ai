"""Pydantic v2 schemas for CloudTrail JSON validation, behavioral windows, and investigation outputs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import unquote
import json

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SessionAttributes(BaseModel):
    model_config = ConfigDict(extra="allow")

    mfaAuthenticated: str | bool | None = None
    creationDate: str | None = None


class SessionIssuer(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str | None = None
    principalId: str | None = None
    arn: str | None = None
    accountId: str | None = None
    userName: str | None = None


class SessionContext(BaseModel):
    model_config = ConfigDict(extra="allow")

    attributes: SessionAttributes | None = None
    sessionIssuer: SessionIssuer | None = None


class UserIdentity(BaseModel):
    """Official AWS CloudTrail userIdentity block."""

    model_config = ConfigDict(extra="allow")

    type: str = Field(default="Unknown", min_length=1)
    principalId: str | None = None
    arn: str | None = None
    accountId: str | None = None
    userName: str | None = None
    invokedBy: str | None = None
    sessionContext: SessionContext | None = None

    def resolved_name(self) -> str:
        if self.userName:
            return self.userName
        if self.sessionContext and self.sessionContext.sessionIssuer and self.sessionContext.sessionIssuer.userName:
            return self.sessionContext.sessionIssuer.userName
        if self.arn:
            tail = self.arn.rsplit("/", 1)[-1].rsplit(":", 1)[-1]
            if tail:
                return tail
        if self.type == "Root":
            return "root"
        if self.principalId:
            return self.principalId.split(":", 1)[0]
        return "unknown"

    def resolved_arn(self, fallback_account: str = "123456789012") -> str:
        if self.arn:
            return self.arn
        if self.sessionContext and self.sessionContext.sessionIssuer and self.sessionContext.sessionIssuer.arn:
            return self.sessionContext.sessionIssuer.arn
        name = self.resolved_name()
        acct = self.accountId or fallback_account
        if self.type == "Root":
            return f"arn:aws:iam::{acct}:root"
        return f"arn:aws:iam::{acct}:user/{name}"


class CloudTrailRecord(BaseModel):
    """Validated AWS CloudTrail management event record (official AWS schema)."""

    model_config = ConfigDict(extra="allow")

    eventVersion: str = Field(default="1.09")
    eventID: str = Field(..., min_length=1)
    eventTime: datetime
    eventSource: str = Field(..., min_length=3)
    eventName: str = Field(..., min_length=1)
    awsRegion: str = Field(default="us-east-1", min_length=2)
    sourceIPAddress: str = Field(default="0.0.0.0", min_length=1)
    userAgent: str = Field(default="unknown")
    userIdentity: UserIdentity
    requestParameters: dict[str, Any] | None = None
    responseElements: dict[str, Any] | None = None
    additionalEventData: dict[str, Any] | None = None
    errorCode: str | None = None
    errorMessage: str | None = None
    readOnly: bool | None = None
    eventType: str = Field(default="AwsApiCall")
    managementEvent: bool = Field(default=True)
    recipientAccountId: str = Field(default="123456789012")

    @field_validator("eventID", "eventSource", "eventName")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Champ obligatoire vide.")
        return cleaned

    @field_validator("eventTime", mode="before")
    @classmethod
    def _parse_utc_time(cls, value: Any) -> datetime:
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, str):
            raw = value.strip()
            if raw.endswith("Z"):
                raw = raw[:-1] + "+00:00"
            dt = datetime.fromisoformat(raw)
        else:
            raise ValueError(f"Format eventTime invalide: {value!r}")
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @field_validator("requestParameters", "responseElements", "additionalEventData", mode="before")
    @classmethod
    def _coerce_optional_dict(cls, value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        if isinstance(value, dict):
            return value
        if isinstance(value, str) and value.strip():
            for candidate in (value, unquote(value)):
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    continue
        return None


class ValidationErrorDetail(BaseModel):
    index: int
    event_id: str | None = None
    reason: str


class ValidationReport(BaseModel):
    source_name: str = "input.json"
    total_raw_records: int
    valid_records: int
    duplicate_records: int
    rejected_records: int
    errors: list[ValidationErrorDetail] = Field(default_factory=list)


class InvestigationClue(BaseModel):
    source: Literal["baseline_rule", "isolation_forest", "random_forest"]
    code: str
    title: str
    detail: str
    impact_score: float = Field(..., ge=0.0, le=100.0)
    related_event_ids: list[str] = Field(default_factory=list)


class NormalizedEventOut(BaseModel):
    event_id: str
    event_time: datetime
    identity_name: str
    identity_arn: str
    identity_type: str
    event_source: str
    event_name: str
    aws_region: str
    source_ip: str
    user_agent: str
    mfa_used: bool
    is_error: bool
    error_code: str | None = None
    target_entity: str | None = None
    window_start: datetime
    window_id: str
    raw_summary: str


class WindowAnomalyOut(BaseModel):
    window_id: str
    identity_name: str
    identity_arn: str
    identity_type: str
    window_start: datetime
    window_end: datetime
    event_count: int
    event_ids: list[str]
    event_names: list[str]
    baseline_score: float
    isolation_forest_score: float
    random_forest_score: float
    hybrid_score: float
    baseline_flagged: bool
    isolation_forest_flagged: bool
    random_forest_flagged: bool
    hybrid_flagged: bool
    severity: Literal["low", "medium", "high", "critical"]
    triggered_rules: list[str]
    features: dict[str, float]
    clues: list[InvestigationClue]


class UserAnomalySummary(BaseModel):
    identity_name: str
    identity_arn: str
    identity_type: str
    total_events: int
    total_windows: int
    anomalous_windows: int
    max_baseline_score: float
    max_isolation_forest_score: float
    max_random_forest_score: float
    max_hybrid_score: float
    is_anomalous: bool
    severity: Literal["normal", "low", "medium", "high", "critical"]
    first_seen: datetime
    last_seen: datetime
    distinct_ips: list[str]
    triggered_rules: list[str]
    top_clues: list[InvestigationClue]


class TimelinePoint(BaseModel):
    window_start: datetime
    identity_name: str
    event_count: int
    baseline_score: float
    isolation_forest_score: float
    random_forest_score: float
    hybrid_score: float
    is_anomalous: bool
    top_reason: str


class AnalysisResponse(BaseModel):
    validation: ValidationReport
    window_minutes: int
    alert_threshold: float
    total_events: int
    total_identities: int
    total_windows: int
    flagged_windows_by_model: dict[str, int]
    anomalous_users_count: int
    users: list[UserAnomalySummary]
    windows: list[WindowAnomalyOut]
    timeline: list[TimelinePoint]
    events: list[NormalizedEventOut]
