"""Unit tests for S4 pandas behavioral feature extraction per identity & time window."""

from __future__ import annotations

import json

from sentinel.features import (
    FEATURE_COLUMNS,
    aggregate_behavioral_windows,
    events_to_dataframe,
)
from sentinel.validator import validate_cloudtrail_json


def test_pandas_aggregation_groups_by_identity_and_15min_window():
    raw_events = [
        {
            "eventID": "w1-a",
            "eventTime": "2026-11-20T02:02:00Z",
            "eventSource": "iam.amazonaws.com",
            "eventName": "ListUsers",
            "sourceIPAddress": "185.220.101.42",
            "userIdentity": {"type": "IAMUser", "userName": "bob.dupont", "sessionContext": {"attributes": {"mfaAuthenticated": "false"}}},
        },
        {
            "eventID": "w1-b",
            "eventTime": "2026-11-20T02:08:00Z",
            "eventSource": "iam.amazonaws.com",
            "eventName": "AttachUserPolicy",
            "sourceIPAddress": "185.220.101.42",
            "requestParameters": {"userName": "alice.martin", "policyArn": "arn:aws:iam::aws:policy/AdministratorAccess"},
            "userIdentity": {"type": "IAMUser", "userName": "bob.dupont", "sessionContext": {"attributes": {"mfaAuthenticated": "false"}}},
        },
        {
            "eventID": "w2-a",
            "eventTime": "2026-11-20T02:20:00Z",  # Next 15-min window!
            "eventSource": "iam.amazonaws.com",
            "eventName": "GetUser",
            "sourceIPAddress": "198.51.100.12",
            "userIdentity": {"type": "IAMUser", "userName": "alice.martin", "sessionContext": {"attributes": {"mfaAuthenticated": "true"}}},
        },
    ]
    records, _ = validate_cloudtrail_json({"Records": raw_events})
    ev_df = events_to_dataframe(records, window_minutes=15)
    win_df = aggregate_behavioral_windows(ev_df, window_minutes=15)

    assert len(win_df) == 2
    for col in FEATURE_COLUMNS:
        assert col in win_df.columns

    bob_win = win_df[win_df["identity_name"] == "bob.dupont"].iloc[0]
    assert bob_win["event_count"] == 2.0
    assert bob_win["off_hours_ratio"] == 1.0
    assert bob_win["external_ip_ratio"] == 1.0
    assert bob_win["no_mfa_ratio"] == 1.0
    assert bob_win["admin_or_wildcard_count"] == 1.0
    assert bob_win["cross_identity_write_count"] == 1.0

    alice_win = win_df[win_df["identity_name"] == "alice.martin"].iloc[0]
    assert alice_win["external_ip_ratio"] == 0.0
    assert alice_win["no_mfa_ratio"] == 0.0
    assert alice_win["admin_or_wildcard_count"] == 0.0


def test_service_principal_trust_is_not_flagged_as_external_attacker():
    role_ev = {
        "eventID": "svc-1",
        "eventTime": "2026-11-20T10:05:00Z",
        "eventSource": "iam.amazonaws.com",
        "eventName": "CreateRole",
        "sourceIPAddress": "192.0.2.10",
        "recipientAccountId": "123456789012",
        "requestParameters": {
            "roleName": "lambda-worker",
            "assumeRolePolicyDocument": json.dumps(
                {
                    "Version": "2012-10-17",
                    "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}],
                }
            ),
        },
        "userIdentity": {"type": "AssumedRole", "arn": "arn:aws:sts::123456789012:assumed-role/ci-terraform-deployer/s1"},
    }
    records, _ = validate_cloudtrail_json({"Records": [role_ev]})
    ev_df = events_to_dataframe(records)
    assert int(ev_df["external_trust"].iloc[0]) == 0
