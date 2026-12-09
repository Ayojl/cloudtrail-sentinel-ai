"""JSON / JSONL / LookupEvents parser and Pydantic validator for AWS CloudTrail logs."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from sentinel.schemas import (
    CloudTrailRecord,
    ValidationErrorDetail,
    ValidationReport,
)

# Ground-truth keys stripped during validation so labels can NEVER leak into features/models
_STRIP_LABEL_KEYS: frozenset[str] = frozenset(
    {"_label", "is_anomaly", "scenario_id", "scenario_name", "attack_instance_id", "ground_truth"}
)


class CloudTrailFormatError(ValueError):
    """Raised when the input text is not recognizable JSON / CloudTrail format."""


def _unwrap_lookup_wrapper(item: dict[str, Any]) -> dict[str, Any]:
    """Support AWS CLI `aws cloudtrail lookup-events` items (`CloudTrailEvent` JSON string)."""
    inner_raw = item.get("CloudTrailEvent")
    if isinstance(inner_raw, str) and inner_raw.strip():
        try:
            inner = json.loads(inner_raw)
            if isinstance(inner, dict):
                if item.get("EventId") and not inner.get("eventID"):
                    inner["eventID"] = item["EventId"]
                if item.get("EventName") and not inner.get("eventName"):
                    inner["eventName"] = item["EventName"]
                if item.get("EventTime") and not inner.get("eventTime"):
                    inner["eventTime"] = str(item["EventTime"])
                return inner
        except json.JSONDecodeError:
            pass
    return item


def _extract_raw_list(text: str) -> list[Any]:
    stripped = text.lstrip("\ufeff").strip()
    if not stripped:
        raise CloudTrailFormatError("Le contenu JSON fourni est vide.")

    # Try standard JSON first
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            for key in ("Records", "records", "Events", "events"):
                if isinstance(parsed.get(key), list):
                    return parsed[key]
            if "eventID" in parsed or "eventName" in parsed or "CloudTrailEvent" in parsed:
                return [parsed]
            raise CloudTrailFormatError(
                "Objet JSON invalide : clé 'Records' (ou 'Events') absente."
            )
        if isinstance(parsed, list):
            return parsed
        raise CloudTrailFormatError("Racine JSON invalide : tableau ou objet 'Records' attendu.")
    except json.JSONDecodeError as first_err:
        # Try JSON Lines (.jsonl)
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(lines) > 1:
            items: list[Any] = []
            for idx, ln in enumerate(lines):
                try:
                    items.append(json.loads(ln))
                except json.JSONDecodeError as ln_err:
                    raise CloudTrailFormatError(
                        f"JSON / JSONL malformé à la ligne {idx + 1}: {ln_err.msg}"
                    ) from ln_err
            return items
        raise CloudTrailFormatError(f"JSON malformé : {first_err.msg}") from first_err


def validate_cloudtrail_json(
    payload: str | bytes | dict[str, Any] | list[Any],
    *,
    source_name: str = "input.json",
) -> tuple[list[CloudTrailRecord], ValidationReport]:
    """Parse, deduplicate, strip any ground-truth metadata, and validate CloudTrail events."""
    if isinstance(payload, bytes):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CloudTrailFormatError("Encodage UTF-8 invalide.") from exc
        raw_items = _extract_raw_list(text)
    elif isinstance(payload, str):
        raw_items = _extract_raw_list(payload)
    elif isinstance(payload, dict):
        raw_items = _extract_raw_list(json.dumps(payload))
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raise CloudTrailFormatError("Type d'entrée non pris en charge.")

    valid_records: list[CloudTrailRecord] = []
    errors: list[ValidationErrorDetail] = []
    seen_ids: set[str] = set()
    duplicates = 0

    for idx, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            errors.append(
                ValidationErrorDetail(
                    index=idx,
                    event_id=None,
                    reason=f"Objet dict attendu, reçu {type(raw).__name__}.",
                )
            )
            continue

        unwrapped = _unwrap_lookup_wrapper(raw)
        clean_dict = {k: v for k, v in unwrapped.items() if k not in _STRIP_LABEL_KEYS}
        candidate_id = str(clean_dict.get("eventID") or "") or None

        try:
            record = CloudTrailRecord.model_validate(clean_dict)
        except ValidationError as exc:
            first_issue = exc.errors()[0]
            loc = ".".join(str(x) for x in first_issue.get("loc", ()))
            msg = first_issue.get("msg", "Validation error")
            errors.append(
                ValidationErrorDetail(
                    index=idx,
                    event_id=candidate_id,
                    reason=f"{loc}: {msg}" if loc else msg,
                )
            )
            continue

        if record.eventID in seen_ids:
            duplicates += 1
            continue
        seen_ids.add(record.eventID)
        valid_records.append(record)

    valid_records.sort(key=lambda r: (r.eventTime, r.eventID))
    report = ValidationReport(
        source_name=source_name,
        total_raw_records=len(raw_items),
        valid_records=len(valid_records),
        duplicate_records=duplicates,
        rejected_records=len(errors),
        errors=errors,
    )
    return valid_records, report
