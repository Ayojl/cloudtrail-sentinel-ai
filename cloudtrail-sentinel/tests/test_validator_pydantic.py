"""Unit tests for CloudTrail JSON parsing & strict Pydantic v2 validation."""

from __future__ import annotations

import json
import pytest

from sentinel.validator import CloudTrailFormatError, validate_cloudtrail_json


def _sample_record(event_id: str = "evt-001", event_name: str = "CreateUser") -> dict:
    return {
        "eventVersion": "1.09",
        "userIdentity": {
            "type": "IAMUser",
            "principalId": "AIDATESTUSER",
            "arn": "arn:aws:iam::123456789012:user/bob.dupont",
            "accountId": "123456789012",
            "userName": "bob.dupont",
            "sessionContext": {"attributes": {"mfaAuthenticated": "true"}},
        },
        "eventTime": "2026-11-20T10:15:30Z",
        "eventSource": "iam.amazonaws.com",
        "eventName": event_name,
        "awsRegion": "us-east-1",
        "sourceIPAddress": "198.51.100.24",
        "userAgent": "aws-cli/2.22.0",
        "requestParameters": {"userName": "new-dev"},
        "responseElements": {},
        "eventID": event_id,
    }


def test_validates_standard_records_envelope():
    payload = {"Records": [_sample_record("e1"), _sample_record("e2", "ListUsers")]}
    records, report = validate_cloudtrail_json(json.dumps(payload))
    assert len(records) == 2
    assert report.valid_records == 2
    assert report.rejected_records == 0
    assert report.duplicate_records == 0


def test_deduplicates_identical_event_ids():
    rec = _sample_record("dup-id")
    records, report = validate_cloudtrail_json({"Records": [rec, rec]})
    assert len(records) == 1
    assert report.duplicate_records == 1


def test_rejects_missing_mandatory_fields_and_reports_errors():
    bad = {"eventID": "bad-1", "eventTime": "2026-11-20T10:00:00Z"}  # missing eventSource, eventName, userIdentity
    records, report = validate_cloudtrail_json({"Records": [_sample_record("ok-1"), bad]})
    assert len(records) == 1
    assert report.valid_records == 1
    assert report.rejected_records == 1
    assert len(report.errors) == 1
    assert report.errors[0].event_id == "bad-1"


def test_strips_ground_truth_labels_preventing_leakage():
    rec = _sample_record("clean-1")
    rec["is_anomaly"] = 1
    rec["scenario_id"] = "SC1_PRIVILEGE_ESCALATION"
    records, _ = validate_cloudtrail_json({"Records": [rec]})
    dumped = records[0].model_dump()
    assert "is_anomaly" not in dumped
    assert "scenario_id" not in dumped


def test_supports_jsonl_and_aws_cli_lookup_events_wrapper():
    r1 = _sample_record("jl-1")
    r2 = _sample_record("jl-2")
    jsonl_text = json.dumps(r1) + "\n" + json.dumps(r2)
    records_jl, _ = validate_cloudtrail_json(jsonl_text)
    assert len(records_jl) == 2

    lookup_wrapper = {
        "Events": [
            {
                "EventId": "lk-1",
                "EventName": "StopLogging",
                "CloudTrailEvent": json.dumps(_sample_record("lk-1", "StopLogging")),
            }
        ]
    }
    records_lk, _ = validate_cloudtrail_json(lookup_wrapper)
    assert len(records_lk) == 1
    assert records_lk[0].eventName == "StopLogging"


def test_raises_on_empty_or_malformed_json():
    with pytest.raises(CloudTrailFormatError):
        validate_cloudtrail_json("   ")
    with pytest.raises(CloudTrailFormatError):
        validate_cloudtrail_json("{not valid json")
