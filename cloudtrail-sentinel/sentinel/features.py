"""Behavioral feature engineering with pandas (PROJET 13 — S4).

Aggregates validated AWS CloudTrail records by `(identity, temporal_window)` into
16 numerical behavioral & IAM-security features without any label leakage.
"""

from __future__ import annotations

from datetime import timedelta
import json
from typing import Any
from urllib.parse import unquote

import numpy as np
import pandas as pd

from sentinel.config import (
    CREDENTIAL_PERSISTENCE_EVENTS,
    DEFAULT_WINDOW_MINUTES,
    IAM_RECON_EVENTS,
    IAM_WRITE_EVENTS,
    LOGGING_TAMPER_EVENTS,
    PRIVILEGED_POLICY_KEYWORDS,
    PRIVILEGE_ESCALATION_EVENTS,
    is_corporate_ip,
    is_off_hours,
)
from sentinel.schemas import CloudTrailRecord

FEATURE_COLUMNS: list[str] = [
    "event_count",
    "unique_event_names",
    "events_per_minute",
    "off_hours_ratio",
    "external_ip_ratio",
    "no_mfa_ratio",
    "error_rate",
    "failed_login_count",
    "iam_recon_count",
    "iam_write_count",
    "admin_or_wildcard_count",
    "cross_identity_write_count",
    "external_trust_count",
    "logging_tamper_count",
    "passrole_chain_count",
    "volume_vs_identity_baseline",
]

FEATURE_DESCRIPTIONS_FR: dict[str, str] = {
    "event_count": "Volume total d'appels API dans la fenêtre",
    "unique_event_names": "Diversité d'actions API distinctes",
    "events_per_minute": "Cadence d'appels par minute (rafale)",
    "off_hours_ratio": "Proportion d'activité hors heures ouvrées (UTC)",
    "external_ip_ratio": "Proportion d'appels depuis une IP hors réseau d'entreprise",
    "no_mfa_ratio": "Proportion d'appels sans authentification MFA",
    "error_rate": "Taux d'erreurs API (AccessDenied / échecs)",
    "failed_login_count": "Échecs d'authentification ConsoleLogin",
    "iam_recon_count": "Appels d'énumération / reconnaissance IAM (List*/Get*)",
    "iam_write_count": "Opérations d'écriture / modification IAM",
    "admin_or_wildcard_count": "Attributions de politiques Admin ou Wildcard (*)",
    "cross_identity_write_count": "Modifications IAM ciblant une autre identité",
    "external_trust_count": "Ouvertures de relation de confiance externe/publique",
    "logging_tamper_count": "Altérations de la journalisation CloudTrail",
    "passrole_chain_count": "Opérations iam:PassRole / exécution indirecte",
    "volume_vs_identity_baseline": "Ratio de volume par rapport à l'habitude de l'identité",
}


def _extract_policy_doc(params: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("policyDocument", "assumeRolePolicyDocument", "document"):
        raw = params.get(key)
        if isinstance(raw, dict) and "Statement" in raw:
            return raw
        if isinstance(raw, str) and raw.strip():
            for cand in (raw, unquote(raw)):
                try:
                    parsed = json.loads(cand)
                    if isinstance(parsed, dict) and "Statement" in parsed:
                        return parsed
                except json.JSONDecodeError:
                    continue
    return None


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val]
    return [str(val)]


def _analyze_policy_semantics(
    params: dict[str, Any], recipient_account: str
) -> tuple[int, int, int, int]:
    """Return (admin_ref, wildcard_grant, external_trust, passrole_grant)."""
    admin_ref = 0
    for key in ("policyArn", "policyName"):
        val = str(params.get(key) or "")
        if any(kw in val for kw in PRIVILEGED_POLICY_KEYWORDS):
            admin_ref = 1

    wildcard_grant = 0
    external_trust = 0
    passrole_grant = 0

    doc = _extract_policy_doc(params)
    if doc:
        stmts = doc.get("Statement")
        stmt_list = [stmts] if isinstance(stmts, dict) else (stmts if isinstance(stmts, list) else [])
        for st in stmt_list:
            if not isinstance(st, dict) or str(st.get("Effect", "")).lower() != "allow":
                continue
            actions = [a.strip() for a in _as_str_list(st.get("Action"))]
            resources = [r.strip() for r in _as_str_list(st.get("Resource"))]
            if any(a in {"*", "iam:*"} for a in actions) and any(r == "*" for r in resources):
                wildcard_grant = 1
            if any(a.lower() == "iam:passrole" for a in actions):
                passrole_grant = 1

            principal = st.get("Principal")
            if isinstance(principal, str) and principal.strip() == "*":
                external_trust = 1
            elif isinstance(principal, dict):
                # Service principals (e.g. lambda.amazonaws.com) are normal cloud patterns, NOT external accounts
                aws_princ = _as_str_list(principal.get("AWS"))
                for p in aws_princ:
                    if p == "*" or (recipient_account and recipient_account not in p and ":iam::" in p):
                        external_trust = 1

    return admin_ref, wildcard_grant, external_trust, passrole_grant


def _extract_mfa(rec: CloudTrailRecord) -> bool:
    if rec.additionalEventData and str(rec.additionalEventData.get("MFAUsed", "")).lower() == "no":
        return False
    if rec.additionalEventData and str(rec.additionalEventData.get("MFAUsed", "")).lower() == "yes":
        return True
    sc = rec.userIdentity.sessionContext
    if sc and sc.attributes and sc.attributes.mfaAuthenticated is not None:
        val = sc.attributes.mfaAuthenticated
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in {"true", "yes", "1"}
    return False


def _extract_target_entity(rec: CloudTrailRecord) -> str | None:
    params = rec.requestParameters or {}
    for k in ("userName", "roleName", "policyName", "policyArn", "name", "functionName"):
        if params.get(k):
            return str(params[k])
    resp = rec.responseElements or {}
    ak = resp.get("accessKey")
    if isinstance(ak, dict) and ak.get("userName"):
        return str(ak["userName"])
    return None


def events_to_dataframe(
    records: list[CloudTrailRecord],
    *,
    window_minutes: int = DEFAULT_WINDOW_MINUTES,
) -> pd.DataFrame:
    """Convert validated CloudTrailRecord objects into an enriched pandas DataFrame."""
    if not records:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    freq = f"{window_minutes}min"

    for rec in records:
        identity_name = rec.userIdentity.resolved_name()
        identity_arn = rec.userIdentity.resolved_arn(rec.recipientAccountId)
        identity_type = rec.userIdentity.type
        params = rec.requestParameters or {}

        ts_pd = pd.Timestamp(rec.eventTime)
        win_start = ts_pd.floor(freq)
        win_id = f"{identity_name}|{win_start.strftime('%Y-%m-%dT%H:%M:%SZ')}"

        mfa_used = _extract_mfa(rec)
        corp_ip = is_corporate_ip(rec.sourceIPAddress)
        off_hrs = is_off_hours(rec.eventTime.hour)

        resp_login = str((rec.responseElements or {}).get("ConsoleLogin", "")).lower()
        is_failed_login = int(rec.eventName == "ConsoleLogin" and (resp_login == "failure" or bool(rec.errorCode)))
        is_err = int(bool(rec.errorCode) or is_failed_login == 1)

        admin_ref, wildcard_grant, ext_trust, passrole_grant = _analyze_policy_semantics(
            params, rec.recipientAccountId
        )

        target_user = params.get("userName")
        if not target_user and isinstance((rec.responseElements or {}).get("accessKey"), dict):
            target_user = rec.responseElements["accessKey"].get("userName")

        is_iam_write = int(rec.eventName in IAM_WRITE_EVENTS)
        cross_id_write = int(
            is_iam_write == 1
            and bool(target_user)
            and str(target_user) != identity_name
            and identity_type != "AssumedRole"
        )
        # Even if AssumedRole, creating access keys or attaching admin policy to a human user is cross-identity
        if is_iam_write == 1 and bool(target_user) and rec.eventName in {"CreateAccessKey", "CreateLoginProfile"} and str(target_user) != identity_name:
            cross_id_write = 1

        passrole_chain = int(
            passrole_grant == 1
            or rec.eventName == "PassRole"
            or (rec.eventName.startswith("CreateFunction") and bool(params.get("role")))
        )
        logging_tamper = int(
            rec.eventName in LOGGING_TAMPER_EVENTS and rec.eventSource.startswith("cloudtrail")
        )

        target_entity = _extract_target_entity(rec)
        summary = f"{rec.eventName} ({rec.eventSource.split('.')[0]})"
        if target_entity:
            summary += f" -> {target_entity}"
        if rec.errorCode:
            summary += f" [{rec.errorCode}]"

        rows.append(
            {
                "event_id": rec.eventID,
                "event_time": ts_pd,
                "window_start": win_start,
                "window_id": win_id,
                "identity_name": identity_name,
                "identity_arn": identity_arn,
                "identity_type": identity_type,
                "event_source": rec.eventSource,
                "event_name": rec.eventName,
                "aws_region": rec.awsRegion,
                "source_ip": rec.sourceIPAddress,
                "user_agent": rec.userAgent,
                "mfa_used": bool(mfa_used),
                "no_mfa": int(not mfa_used),
                "external_ip": int(not corp_ip),
                "off_hours": int(off_hrs),
                "is_error": is_err,
                "error_code": rec.errorCode,
                "failed_login": is_failed_login,
                "iam_recon": int(rec.eventName in IAM_RECON_EVENTS),
                "iam_write": is_iam_write,
                "priv_esc_op": int(rec.eventName in PRIVILEGE_ESCALATION_EVENTS),
                "persistence_op": int(rec.eventName in CREDENTIAL_PERSISTENCE_EVENTS),
                "admin_or_wildcard": int(admin_ref == 1 or wildcard_grant == 1 or rec.eventName == "SetDefaultPolicyVersion"),
                "admin_policy_ref": admin_ref,
                "wildcard_grant": wildcard_grant,
                "cross_identity_write": cross_id_write,
                "external_trust": ext_trust,
                "logging_tamper": logging_tamper,
                "passrole_chain": passrole_chain,
                "target_entity": target_entity,
                "raw_summary": summary,
            }
        )

    df = pd.DataFrame(rows).sort_values(["event_time", "event_id"]).reset_index(drop=True)
    return df


def compute_identity_volume_baselines(windows_df: pd.DataFrame) -> dict[str, float]:
    """Compute historical mean event_count per identity (fit on normal training windows only)."""
    if windows_df.empty:
        return {}
    means = windows_df.groupby("identity_name")["event_count"].mean().to_dict()
    return {str(k): max(float(v), 1.0) for k, v in means.items()}


def aggregate_behavioral_windows(
    events_df: pd.DataFrame,
    *,
    window_minutes: int = DEFAULT_WINDOW_MINUTES,
    identity_baselines: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Aggregate event DataFrame by (identity, temporal window) into behavioral feature vectors."""
    if events_df.empty:
        return pd.DataFrame()

    grouped = events_df.groupby(
        ["window_id", "identity_name", "identity_arn", "identity_type", "window_start"],
        sort=True,
    )

    records: list[dict[str, Any]] = []
    for (win_id, id_name, id_arn, id_type, win_start), grp in grouped:
        n_events = len(grp)
        span_min = max(
            (grp["event_time"].max() - grp["event_time"].min()).total_seconds() / 60.0,
            1.0,
        )
        ev_per_min = float(n_events) / span_min

        base_vol = (identity_baselines or {}).get(id_name, 5.0)
        vol_ratio = float(n_events) / max(base_vol, 1.0)

        records.append(
            {
                "window_id": win_id,
                "identity_name": id_name,
                "identity_arn": id_arn,
                "identity_type": id_type,
                "window_start": win_start,
                "window_end": win_start + timedelta(minutes=window_minutes),
                "first_event_time": grp["event_time"].min(),
                "last_event_time": grp["event_time"].max(),
                "event_ids": grp["event_id"].tolist(),
                "event_names": grp["event_name"].tolist(),
                "distinct_ips": grp["source_ip"].unique().tolist(),
                # --- 16 numerical behavioral features ---
                "event_count": float(n_events),
                "unique_event_names": float(grp["event_name"].nunique()),
                "events_per_minute": round(ev_per_min, 4),
                "off_hours_ratio": round(float(grp["off_hours"].mean()), 4),
                "external_ip_ratio": round(float(grp["external_ip"].mean()), 4),
                "no_mfa_ratio": round(float(grp["no_mfa"].mean()), 4),
                "error_rate": round(float(grp["is_error"].mean()), 4),
                "failed_login_count": float(grp["failed_login"].sum()),
                "iam_recon_count": float(grp["iam_recon"].sum()),
                "iam_write_count": float(grp["iam_write"].sum()),
                "admin_or_wildcard_count": float(grp["admin_or_wildcard"].sum()),
                "cross_identity_write_count": float(grp["cross_identity_write"].sum()),
                "external_trust_count": float(grp["external_trust"].sum()),
                "logging_tamper_count": float(grp["logging_tamper"].sum()),
                "passrole_chain_count": float(grp["passrole_chain"].sum()),
                "volume_vs_identity_baseline": round(vol_ratio, 4),
            }
        )

    out = pd.DataFrame(records).sort_values(["window_start", "identity_name"]).reset_index(drop=True)
    # Ensure numerical stability
    out[FEATURE_COLUMNS] = out[FEATURE_COLUMNS].astype(float).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out
