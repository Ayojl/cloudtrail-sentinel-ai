"""Synthetic AWS CloudTrail corpus & scenario generator (PROJET 13 — S1 & S2).

Generates realistic, schema-compliant AWS CloudTrail management events (v1.09)
covering:
  - Rich multi-identity normal enterprise activity (developers, IAM admin
    maintenance, on-call night SRE with MFA, CI/CD Terraform role, security
    auditor role) to realistically test False Positive Rates per identity;
  - 3 core suspicious IAM scenarios (S1):
      * SC1_PRIVILEGE_ESCALATION : Escalade de privilèges IAM (directe, inline
        wildcard, activation de version, et variante furtive PassRole+Lambda)
      * SC2_RECON_PERSISTENCE    : Reconnaissance IAM massive + création de clés
        d'accès persistantes sur autrui (multi-fenêtres pour mesurer le délai
        de détection Δt)
      * SC3_DEFENSE_EVASION      : Connexion sans MFA / brute-force + sabotage
        CloudTrail (StopLogging/PutEventSelectors) + backdoor AssumeRole externe
        (incluant une variante furtive "low-and-slow" à 1 seul appel critique).

Ground-truth labels are NEVER embedded in the exported CloudTrail JSON files;
they are saved into separate CSV sidecars (`*_labels.csv`) to guarantee zero
label leakage into feature extraction or model inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
from typing import Any
import uuid

import pandas as pd

from sentinel.config import (
    AWS_ACCOUNT_ID,
    CORPUS_DIR,
    EXTERNAL_ATTACKER_ACCOUNT,
    RANDOM_SEED,
    SOUTENANCE_DIR,
)

SCENARIO_DEFINITIONS: dict[str, dict[str, str]] = {
    "NORMAL": {
        "name": "Activité normale d'entreprise",
        "description": "Lectures IAM, sessions MFA légitimes, déploiements CI/CD cadrés et maintenance admin autorisée.",
    },
    "SC1_PRIVILEGE_ESCALATION": {
        "name": "Scénario 1 — Escalade de privilèges IAM",
        "description": "Élévation non autorisée via politiques gérées admin, politiques inline wildcard, changement de version par défaut ou chaîne iam:PassRole.",
    },
    "SC2_RECON_PERSISTENCE": {
        "name": "Scénario 2 — Reconnaissance IAM & persistance par clés",
        "description": "Énumération rapide des identités/droits (avec erreurs AccessDenied) suivie de la création de clés d'accès ou profils sur un tiers.",
    },
    "SC3_DEFENSE_EVASION": {
        "name": "Scénario 3 — Sabotage CloudTrail & porte dérobée Cross-Account",
        "description": "Authentification sans MFA ou brute-force, arrêt/réduction des traces CloudTrail et ouverture d'une relation de confiance externe.",
    },
}


@dataclass(frozen=True)
class IdentityProfile:
    name: str
    identity_type: str  # IAMUser | AssumedRole
    home_ips: tuple[str, ...]
    user_agent: str
    role_kind: str  # dev | admin | sre | cicd | auditor


IDENTITIES: tuple[IdentityProfile, ...] = (
    IdentityProfile(
        "alice.martin",
        "IAMUser",
        ("198.51.100.12", "198.51.100.13"),
        "aws-cli/2.22.0 Python/3.12.6 Linux/6.8.0",
        "admin",
    ),
    IdentityProfile(
        "bob.dupont",
        "IAMUser",
        ("198.51.100.24",),
        "aws-cli/2.21.4 Python/3.11.9 Windows/11",
        "dev",
    ),
    IdentityProfile(
        "claire.benali",
        "IAMUser",
        ("198.51.100.31", "203.0.113.19"),
        "Boto3/1.35.80 Python/3.12.4 Darwin/23.6.0",
        "dev",
    ),
    IdentityProfile(
        "david.chen",
        "IAMUser",
        ("198.51.100.45",),
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) AppleWebKit/537.36",
        "dev",
    ),
    IdentityProfile(
        "emma.rossi",
        "IAMUser",
        ("198.51.100.52",),
        "aws-cli/2.22.1 Python/3.12.2 Linux/6.6.0",
        "dev",
    ),
    IdentityProfile(
        "frank.ops",
        "IAMUser",
        ("203.0.113.55", "198.51.100.60"),
        "aws-cli/2.22.0 Python/3.12.6 Linux/6.8.0",
        "sre",
    ),
    IdentityProfile(
        "ci-terraform-deployer",
        "AssumedRole",
        ("192.0.2.10",),
        "HashiCorp-Terraform/1.9.8 (+https://www.terraform.io) aws-sdk-go-v2/1.32.0",
        "cicd",
    ),
    IdentityProfile(
        "sec-auditor-role",
        "AssumedRole",
        ("198.51.100.88",),
        "aws-sdk-python/1.35.99 SecurityScanner/2.1",
        "auditor",
    ),
)

ATTACKER_IPS: tuple[str, ...] = (
    "185.220.101.42",
    "91.214.124.17",
    "45.155.205.93",
    "179.43.176.28",
    "103.251.167.81",
)


class EventBuilder:
    """Deterministic builder producing CloudTrail v1.09 JSON records + separate label rows."""

    def __init__(self, seed: int = RANDOM_SEED) -> None:
        self.rng = random.Random(seed)
        self.counter = 0
        self.records: list[dict[str, Any]] = []
        self.labels: list[dict[str, Any]] = []

    def _next_id(self, salt: str) -> str:
        self.counter += 1
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"sentinel-{salt}-{self.counter}-{self.rng.random()}"))

    def _user_identity(
        self,
        profile: IdentityProfile,
        *,
        mfa: bool = True,
        as_root: bool = False,
    ) -> dict[str, Any]:
        if as_root:
            return {
                "type": "Root",
                "principalId": AWS_ACCOUNT_ID,
                "arn": f"arn:aws:iam::{AWS_ACCOUNT_ID}:root",
                "accountId": AWS_ACCOUNT_ID,
                "sessionContext": {
                    "attributes": {
                        "mfaAuthenticated": "true" if mfa else "false",
                        "creationDate": "2026-10-01T00:00:00Z",
                    }
                },
            }
        if profile.identity_type == "AssumedRole":
            return {
                "type": "AssumedRole",
                "principalId": f"AROA{profile.name[:8].upper()}:session-01",
                "arn": f"arn:aws:sts::{AWS_ACCOUNT_ID}:assumed-role/{profile.name}/session-01",
                "accountId": AWS_ACCOUNT_ID,
                "sessionContext": {
                    "attributes": {
                        "mfaAuthenticated": "true" if mfa else "false",
                        "creationDate": "2026-10-01T08:00:00Z",
                    },
                    "sessionIssuer": {
                        "type": "Role",
                        "principalId": f"AROA{profile.name[:8].upper()}",
                        "arn": f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/{profile.name}",
                        "accountId": AWS_ACCOUNT_ID,
                        "userName": profile.name,
                    },
                },
            }
        return {
            "type": "IAMUser",
            "principalId": f"AIDA{profile.name.replace('.', '').upper()[:12]}",
            "arn": f"arn:aws:iam::{AWS_ACCOUNT_ID}:user/{profile.name}",
            "accountId": AWS_ACCOUNT_ID,
            "userName": profile.name,
            "sessionContext": {
                "attributes": {
                    "mfaAuthenticated": "true" if mfa else "false",
                    "creationDate": "2026-10-01T08:00:00Z",
                }
            },
        }

    def add(
        self,
        *,
        when: datetime,
        profile: IdentityProfile,
        event_name: str,
        event_source: str = "iam.amazonaws.com",
        aws_region: str = "us-east-1",
        source_ip: str | None = None,
        user_agent: str | None = None,
        mfa: bool = True,
        as_root: bool = False,
        read_only: bool = True,
        request_parameters: dict[str, Any] | None = None,
        response_elements: dict[str, Any] | None = None,
        additional_event_data: dict[str, Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        is_anomaly: int = 0,
        scenario_id: str = "NORMAL",
        attack_instance_id: str = "",
        attack_start_time: datetime | None = None,
    ) -> str:
        ts = when.astimezone(timezone.utc)
        eid = self._next_id(f"{profile.name}-{event_name}-{ts.isoformat()}")
        ip = source_ip or self.rng.choice(profile.home_ips)
        ua = user_agent or profile.user_agent

        record: dict[str, Any] = {
            "eventVersion": "1.09",
            "userIdentity": self._user_identity(profile, mfa=mfa, as_root=as_root),
            "eventTime": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "eventSource": event_source,
            "eventName": event_name,
            "awsRegion": aws_region,
            "sourceIPAddress": ip,
            "userAgent": ua,
            "requestParameters": request_parameters or {},
            "responseElements": response_elements or {},
            "eventID": eid,
            "readOnly": read_only,
            "eventType": "AwsConsoleSignIn" if event_name == "ConsoleLogin" else "AwsApiCall",
            "managementEvent": True,
            "recipientAccountId": AWS_ACCOUNT_ID,
        }
        if additional_event_data:
            record["additionalEventData"] = additional_event_data
        if error_code:
            record["errorCode"] = error_code
            record["errorMessage"] = error_message or f"User is not authorized to perform {event_name}."

        self.records.append(record)
        self.labels.append(
            {
                "event_id": eid,
                "event_time": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "identity_name": "root" if as_root else profile.name,
                "is_anomaly": int(is_anomaly),
                "scenario_id": scenario_id,
                "scenario_name": SCENARIO_DEFINITIONS[scenario_id]["name"],
                "attack_instance_id": attack_instance_id,
                "attack_start_time": (
                    attack_start_time.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if attack_start_time
                    else ""
                ),
            }
        )
        return eid


def _by_name(name: str) -> IdentityProfile:
    for p in IDENTITIES:
        if p.name == name:
            return p
    raise KeyError(name)


def _generate_normal_day(builder: EventBuilder, base_day: datetime) -> None:
    """Populate realistic normal enterprise activity for one UTC calendar day."""
    rng = builder.rng

    # 1. Developer daytime sessions (bob, claire, david, emma)
    dev_events = [
        ("GetUser", "iam.amazonaws.com", True),
        ("ListRoles", "iam.amazonaws.com", True),
        ("AssumeRole", "sts.amazonaws.com", False),
        ("GetCallerIdentity", "sts.amazonaws.com", True),
        ("DescribeInstances", "ec2.amazonaws.com", True),
        ("ListBuckets", "s3.amazonaws.com", True),
        ("ListFunctions20150331", "lambda.amazonaws.com", True),
    ]
    for dev_name in ("bob.dupont", "claire.benali", "david.chen", "emma.rossi"):
        prof = _by_name(dev_name)
        sessions = rng.randint(2, 4)
        for _ in range(sessions):
            hour = rng.randint(8, 17)
            minute = rng.randint(0, 52)
            t0 = base_day.replace(hour=hour, minute=minute, second=rng.randint(0, 45))
            # Optional MFA console login at start of session
            if rng.random() < 0.35:
                builder.add(
                    when=t0,
                    profile=prof,
                    event_name="ConsoleLogin",
                    event_source="signin.amazonaws.com",
                    read_only=False,
                    mfa=True,
                    response_elements={"ConsoleLogin": "Success"},
                    additional_event_data={"MFAUsed": "Yes"},
                )
            n_calls = rng.randint(3, 8)
            for step in range(n_calls):
                ev_name, ev_src, ro = rng.choice(dev_events)
                is_err = rng.random() < 0.04
                params: dict[str, Any] = {}
                if ev_name == "AssumeRole":
                    params = {"roleArn": f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/app-readonly-role"}
                builder.add(
                    when=t0 + timedelta(seconds=25 * (step + 1) + rng.randint(0, 20)),
                    profile=prof,
                    event_name=ev_name,
                    event_source=ev_src,
                    read_only=ro,
                    mfa=True,
                    request_parameters=params,
                    error_code="AccessDenied" if is_err else None,
                )

    # 2. IAM Security Admin (alice.martin): normal scoped maintenance + occasional busy sprint
    alice = _by_name("alice.martin")
    t_admin = base_day.replace(hour=rng.randint(9, 16), minute=rng.randint(0, 40), second=10)
    builder.add(
        when=t_admin,
        profile=alice,
        event_name="ConsoleLogin",
        event_source="signin.amazonaws.com",
        read_only=False,
        mfa=True,
        response_elements={"ConsoleLogin": "Success"},
        additional_event_data={"MFAUsed": "Yes"},
    )
    scoped_doc = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:ListBucket"],
                "Resource": "arn:aws:s3:::enterprise-analytics-logs/*",
            }
        ],
    }
    admin_ops = [
        ("GetAccountSummary", True, {}),
        ("ListUsers", True, {}),
        ("ListPolicies", True, {}),
        ("CreatePolicy", False, {"policyName": "ScopedAnalyticsRead", "policyDocument": json.dumps(scoped_doc)}),
        ("AttachUserPolicy", False, {"userName": "claire.benali", "policyArn": "arn:aws:iam::aws:policy/ReadOnlyAccess"}),
    ]
    # Every 3rd day, Alice performs a larger scheduled IAM audit/onboarding sprint (realistic FP test!)
    if base_day.day % 3 == 0:
        admin_ops.extend(
            [
                ("CreateUser", False, {"userName": f"svc-report-{base_day.day}"}),
                ("AttachUserPolicy", False, {"userName": f"svc-report-{base_day.day}", "policyArn": "arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess"}),
                ("CreateAccessKey", False, {"userName": "alice.martin"}),  # Self key rotation!
                ("DeleteAccessKey", False, {"userName": "alice.martin", "accessKeyId": "AKIAOLDSELFKEY001"}),
                ("ListRoles", True, {}),
                ("GetRole", True, {"roleName": "app-readonly-role"}),
            ]
        )
    for idx, (ev_name, ro, params) in enumerate(admin_ops):
        builder.add(
            when=t_admin + timedelta(seconds=40 * (idx + 1)),
            profile=alice,
            event_name=ev_name,
            event_source="iam.amazonaws.com",
            read_only=ro,
            mfa=True,
            request_parameters=params,
        )

    # 3. SRE On-Call (frank.ops): daytime ops + occasional legitimate 02:30 AM MFA incident check
    frank = _by_name("frank.ops")
    t_sre = base_day.replace(hour=11, minute=15, second=0)
    for idx, (ev_name, src) in enumerate(
        [("DescribeInstances", "ec2.amazonaws.com"), ("GetRole", "iam.amazonaws.com"), ("DescribeTrails", "cloudtrail.amazonaws.com")]
    ):
        builder.add(when=t_sre + timedelta(seconds=30 * idx), profile=frank, event_name=ev_name, event_source=src, mfa=True)

    if base_day.day % 2 == 1:
        t_night = base_day.replace(hour=2, minute=25, second=0)
        builder.add(
            when=t_night,
            profile=frank,
            event_name="ConsoleLogin",
            event_source="signin.amazonaws.com",
            read_only=False,
            mfa=True,
            source_ip="203.0.113.55",
            response_elements={"ConsoleLogin": "Success"},
            additional_event_data={"MFAUsed": "Yes"},
        )
        for idx, (ev_name, src) in enumerate(
            [("DescribeInstances", "ec2.amazonaws.com"), ("GetCallerIdentity", "sts.amazonaws.com"), ("GetRole", "iam.amazonaws.com")]
        ):
            builder.add(
                when=t_night + timedelta(seconds=25 * (idx + 1)),
                profile=frank,
                event_name=ev_name,
                event_source=src,
                source_ip="203.0.113.55",
                mfa=True,
            )

    # 4. CI/CD Terraform Role (ci-terraform-deployer): automated daytime bursts
    cicd = _by_name("ci-terraform-deployer")
    for run_hour in (10, 15):
        t_ci = base_day.replace(hour=run_hour, minute=5, second=0)
        service_trust = {
            "Version": "2012-10-17",
            "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}],
        }
        ci_calls = [
            ("GetCallerIdentity", "sts.amazonaws.com", True, {}),
            ("GetRole", "iam.amazonaws.com", True, {"roleName": "lambda-worker-role"}),
            ("ListRolePolicies", "iam.amazonaws.com", True, {"roleName": "lambda-worker-role"}),
            ("ListAttachedRolePolicies", "iam.amazonaws.com", True, {"roleName": "lambda-worker-role"}),
            ("GetPolicy", "iam.amazonaws.com", True, {"policyArn": f"arn:aws:iam::{AWS_ACCOUNT_ID}:policy/ScopedAnalyticsRead"}),
            ("CreateRole", "iam.amazonaws.com", False, {"roleName": f"lambda-exec-{base_day.day}-{run_hour}", "assumeRolePolicyDocument": json.dumps(service_trust)}),
            ("DescribeInstances", "ec2.amazonaws.com", True, {}),
            ("ListBuckets", "s3.amazonaws.com", True, {}),
        ]
        for idx, (ev_name, src, ro, params) in enumerate(ci_calls):
            builder.add(
                when=t_ci + timedelta(seconds=12 * idx),
                profile=cicd,
                event_name=ev_name,
                event_source=src,
                read_only=ro,
                mfa=True,
                request_parameters=params,
            )

    # 5. Security Auditor Role (sec-auditor-role): scheduled daytime read-only scan
    auditor = _by_name("sec-auditor-role")
    t_aud = base_day.replace(hour=13, minute=30, second=0)
    for idx, ev_name in enumerate(
        ("GetAccountSummary", "ListUsers", "ListRoles", "ListGroups", "ListPolicies", "GenerateCredentialReport")
    ):
        builder.add(
            when=t_aud + timedelta(seconds=20 * idx),
            profile=auditor,
            event_name=ev_name,
            event_source="iam.amazonaws.com",
            read_only=True,
            mfa=True,
        )


def _inject_sc1_privilege_escalation(
    builder: EventBuilder,
    *,
    when: datetime,
    victim: IdentityProfile,
    attacker_ip: str,
    instance_id: str,
    variant: str = "direct_admin",
) -> None:
    """Inject Scenario 1: IAM Privilege Escalation."""
    t0 = when
    if variant == "direct_admin":
        steps = [
            (0, "GetUser", "iam.amazonaws.com", True, {"userName": victim.name}, None),
            (25, "ListAttachedUserPolicies", "iam.amazonaws.com", True, {"userName": victim.name}, None),
            (
                65,
                "AttachUserPolicy",
                "iam.amazonaws.com",
                False,
                {"userName": "bob.dupont", "policyArn": "arn:aws:iam::aws:policy/AdministratorAccess"},
                None,
            ),
            (
                110,
                "PutUserPolicy",
                "iam.amazonaws.com",
                False,
                {
                    "userName": victim.name,
                    "policyName": "EmergencyAdminInline",
                    "policyDocument": json.dumps(
                        {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "*", "Resource": "*"}]}
                    ),
                },
                None,
            ),
        ]
    elif variant == "policy_version_swap":
        steps = [
            (0, "ListPolicies", "iam.amazonaws.com", True, {}, None),
            (
                40,
                "CreatePolicyVersion",
                "iam.amazonaws.com",
                False,
                {
                    "policyArn": f"arn:aws:iam::{AWS_ACCOUNT_ID}:policy/DevSupportPolicy",
                    "setAsDefault": True,
                    "policyDocument": json.dumps(
                        {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": ["iam:*", "sts:*"], "Resource": "*"}]}
                    ),
                },
                None,
            ),
            (
                85,
                "SetDefaultPolicyVersion",
                "iam.amazonaws.com",
                False,
                {"policyArn": f"arn:aws:iam::{AWS_ACCOUNT_ID}:policy/DevSupportPolicy", "versionId": "v4"},
                None,
            ),
        ]
    else:
        # Subtle indirect privilege escalation: PassRole + Lambda CreateFunction WITHOUT '*' or AdministratorAccess ARN!
        steps = [
            (0, "ListRoles", "iam.amazonaws.com", True, {}, None),
            (
                35,
                "PutUserPolicy",
                "iam.amazonaws.com",
                False,
                {
                    "userName": victim.name,
                    "policyName": "LambdaDeployHelper",
                    "policyDocument": json.dumps(
                        {
                            "Version": "2012-10-17",
                            "Statement": [
                                {
                                    "Effect": "Allow",
                                    "Action": ["iam:PassRole", "lambda:CreateFunction", "lambda:InvokeFunction"],
                                    "Resource": f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/prod-admin-exec-role",
                                }
                            ],
                        }
                    ),
                },
                None,
            ),
            (
                75,
                "PassRole",
                "iam.amazonaws.com",
                False,
                {"roleArn": f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/prod-admin-exec-role"},
                None,
            ),
            (
                95,
                "CreateFunction20150331",
                "lambda.amazonaws.com",
                False,
                {"functionName": "exfil-escalate-fn", "role": f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/prod-admin-exec-role"},
                None,
            ),
        ]

    for offset_s, ev_name, src, ro, params, err in steps:
        builder.add(
            when=t0 + timedelta(seconds=offset_s),
            profile=victim,
            event_name=ev_name,
            event_source=src,
            source_ip=attacker_ip,
            user_agent="aws-cli/2.15.0 Python/3.11.4 Kali-Linux",
            mfa=False,
            read_only=ro,
            request_parameters=params,
            error_code=err,
            is_anomaly=1,
            scenario_id="SC1_PRIVILEGE_ESCALATION",
            attack_instance_id=instance_id,
            attack_start_time=t0,
        )


def _inject_sc2_recon_persistence(
    builder: EventBuilder,
    *,
    when: datetime,
    victim: IdentityProfile,
    attacker_ip: str,
    instance_id: str,
    recon_only: bool = False,
) -> None:
    """Inject Scenario 2: Multi-window IAM Reconnaissance Burst -> Cross-User AccessKey Persistence."""
    t0 = when
    recon_calls = [
        ("GetCallerIdentity", "sts.amazonaws.com", None),
        ("ListUsers", "iam.amazonaws.com", None),
        ("ListRoles", "iam.amazonaws.com", None),
        ("ListGroups", "iam.amazonaws.com", None),
        ("ListPolicies", "iam.amazonaws.com", None),
        ("GetAccountAuthorizationDetails", "iam.amazonaws.com", "AccessDenied"),
        ("GetAccountSummary", "iam.amazonaws.com", "AccessDenied"),
        ("ListAttachedUserPolicies", "iam.amazonaws.com", None),
        ("ListUserPolicies", "iam.amazonaws.com", None),
        ("ListAccessKeys", "iam.amazonaws.com", None),
        ("GenerateCredentialReport", "iam.amazonaws.com", "AccessDenied"),
        ("GetUser", "iam.amazonaws.com", None),
        ("ListAttachedRolePolicies", "iam.amazonaws.com", None),
        ("GetPolicy", "iam.amazonaws.com", None),
        ("ListAccessKeys", "iam.amazonaws.com", "AccessDenied"),
        ("GetRole", "iam.amazonaws.com", None),
    ]
    # Window 1: rapid enumeration burst (t0 .. t0 + 4m)
    for idx, (ev_name, src, err) in enumerate(recon_calls):
        builder.add(
            when=t0 + timedelta(seconds=14 * idx),
            profile=victim,
            event_name=ev_name,
            event_source=src,
            source_ip=attacker_ip,
            user_agent="Boto3/1.34.0 Pacu/1.5.2",
            mfa=False,
            read_only=True,
            request_parameters={"userName": "alice.martin"} if "User" in ev_name else {},
            error_code=err,
            is_anomaly=1,
            scenario_id="SC2_RECON_PERSISTENCE",
            attack_instance_id=instance_id,
            attack_start_time=t0,
        )

    if recon_only:
        return

    # Window 2 (+17 minutes -> next 15m window!): attacker creates backdoor user/keys on another identity
    t_persist = t0 + timedelta(minutes=17)
    persistence_steps = [
        (0, "CreateUser", {"userName": f"backup-sync-{instance_id[-2:]}"}),
        (30, "CreateAccessKey", {"userName": "alice.martin"}),
        (65, "CreateAccessKey", {"userName": f"backup-sync-{instance_id[-2:]}"}),
        (105, "CreateLoginProfile", {"userName": f"backup-sync-{instance_id[-2:]}"}),
    ]
    for offset_s, ev_name, params in persistence_steps:
        builder.add(
            when=t_persist + timedelta(seconds=offset_s),
            profile=victim,
            event_name=ev_name,
            event_source="iam.amazonaws.com",
            source_ip=attacker_ip,
            user_agent="Boto3/1.34.0 Pacu/1.5.2",
            mfa=False,
            read_only=False,
            request_parameters=params,
            response_elements={"accessKey": {"accessKeyId": "AKIAATTACKERPERSIST", "userName": params["userName"]}}
            if ev_name == "CreateAccessKey"
            else {},
            is_anomaly=1,
            scenario_id="SC2_RECON_PERSISTENCE",
            attack_instance_id=instance_id,
            attack_start_time=t0,
        )


def _inject_sc3_defense_evasion(
    builder: EventBuilder,
    *,
    when: datetime,
    victim: IdentityProfile,
    attacker_ip: str,
    instance_id: str,
    stealth_single_event: bool = False,
) -> None:
    """Inject Scenario 3: Console No-MFA / Brute-force + CloudTrail Tampering + External Role Backdoor."""
    t0 = when
    external_trust = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"AWS": f"arn:aws:iam::{EXTERNAL_ATTACKER_ACCOUNT}:root"},
                "Action": "sts:AssumeRole",
            }
        ],
    }

    if stealth_single_event:
        # Low-and-slow insider stealth attack: corporate IP, daytime, MFA=True, just 1 silent external trust backdoor!
        builder.add(
            when=t0,
            profile=victim,
            event_name="UpdateAssumeRolePolicy",
            event_source="iam.amazonaws.com",
            source_ip=victim.home_ips[0],
            mfa=True,
            read_only=False,
            request_parameters={
                "roleName": "prod-data-export-role",
                "policyDocument": json.dumps(external_trust),
            },
            is_anomaly=1,
            scenario_id="SC3_DEFENSE_EVASION",
            attack_instance_id=instance_id,
            attack_start_time=t0,
        )
        return

    # Failed ConsoleLogin brute-force -> Success without MFA -> StopLogging -> External AssumeRole backdoor
    for attempt in range(3):
        builder.add(
            when=t0 + timedelta(seconds=12 * attempt),
            profile=victim,
            event_name="ConsoleLogin",
            event_source="signin.amazonaws.com",
            source_ip=attacker_ip,
            mfa=False,
            read_only=False,
            response_elements={"ConsoleLogin": "Failure"},
            additional_event_data={"MFAUsed": "No"},
            error_code="FailedAuthentication",
            error_message="Failed authentication",
            is_anomaly=1,
            scenario_id="SC3_DEFENSE_EVASION",
            attack_instance_id=instance_id,
            attack_start_time=t0,
        )

    builder.add(
        when=t0 + timedelta(seconds=48),
        profile=victim,
        event_name="ConsoleLogin",
        event_source="signin.amazonaws.com",
        source_ip=attacker_ip,
        mfa=False,
        read_only=False,
        response_elements={"ConsoleLogin": "Success"},
        additional_event_data={"MFAUsed": "No"},
        is_anomaly=1,
        scenario_id="SC3_DEFENSE_EVASION",
        attack_instance_id=instance_id,
        attack_start_time=t0,
    )
    builder.add(
        when=t0 + timedelta(seconds=85),
        profile=victim,
        event_name="StopLogging",
        event_source="cloudtrail.amazonaws.com",
        source_ip=attacker_ip,
        mfa=False,
        read_only=False,
        request_parameters={"name": "org-management-trail"},
        is_anomaly=1,
        scenario_id="SC3_DEFENSE_EVASION",
        attack_instance_id=instance_id,
        attack_start_time=t0,
    )
    builder.add(
        when=t0 + timedelta(seconds=130),
        profile=victim,
        event_name="UpdateAssumeRolePolicy",
        event_source="iam.amazonaws.com",
        source_ip=attacker_ip,
        mfa=False,
        read_only=False,
        request_parameters={
            "roleName": "prod-admin-role",
            "policyDocument": json.dumps(external_trust),
        },
        is_anomaly=1,
        scenario_id="SC3_DEFENSE_EVASION",
        attack_instance_id=instance_id,
        attack_start_time=t0,
    )


def _save_split(builder: EventBuilder, json_path: Path, labels_path: Path) -> tuple[int, int]:
    order = sorted(range(len(builder.records)), key=lambda i: (builder.records[i]["eventTime"], builder.records[i]["eventID"]))
    sorted_records = [builder.records[i] for i in order]
    sorted_labels = [builder.labels[i] for i in order]

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({"Records": sorted_records}, indent=2), encoding="utf-8")
    pd.DataFrame(sorted_labels).to_csv(labels_path, index=False)
    n_anom = sum(row["is_anomaly"] for row in sorted_labels)
    return len(sorted_records), n_anom


def generate_all_datasets(
    corpus_dir: Path = CORPUS_DIR,
    soutenance_dir: Path = SOUTENANCE_DIR,
) -> dict[str, Any]:
    """Generate Training corpus, Held-Out Evaluation corpus, and Soutenance demo files."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    soutenance_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. TRAINING CORPUS (12 days: 2026-10-01 .. 2026-10-12)
    # ------------------------------------------------------------------ #
    train_b = EventBuilder(seed=RANDOM_SEED)
    train_start = datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc)
    for d in range(12):
        _generate_normal_day(train_b, train_start + timedelta(days=d))

    # Inject 9 labeled attack sequences across training days (3 per scenario)
    _inject_sc1_privilege_escalation(
        train_b, when=train_start + timedelta(days=2, hours=2, minutes=15),
        victim=_by_name("bob.dupont"), attacker_ip=ATTACKER_IPS[0], instance_id="TR-SC1-01", variant="direct_admin"
    )
    _inject_sc1_privilege_escalation(
        train_b, when=train_start + timedelta(days=5, hours=22, minutes=30),
        victim=_by_name("david.chen"), attacker_ip=ATTACKER_IPS[1], instance_id="TR-SC1-02", variant="policy_version_swap"
    )
    _inject_sc1_privilege_escalation(
        train_b, when=train_start + timedelta(days=9, hours=14, minutes=20),
        victim=_by_name("emma.rossi"), attacker_ip=ATTACKER_IPS[2], instance_id="TR-SC1-03", variant="direct_admin"
    )

    _inject_sc2_recon_persistence(
        train_b, when=train_start + timedelta(days=3, hours=1, minutes=5),
        victim=_by_name("claire.benali"), attacker_ip=ATTACKER_IPS[1], instance_id="TR-SC2-01"
    )
    _inject_sc2_recon_persistence(
        train_b, when=train_start + timedelta(days=7, hours=23, minutes=5),
        victim=_by_name("bob.dupont"), attacker_ip=ATTACKER_IPS[3], instance_id="TR-SC2-02"
    )
    _inject_sc2_recon_persistence(
        train_b, when=train_start + timedelta(days=10, hours=3, minutes=35),
        victim=_by_name("david.chen"), attacker_ip=ATTACKER_IPS[0], instance_id="TR-SC2-03"
    )

    _inject_sc3_defense_evasion(
        train_b, when=train_start + timedelta(days=4, hours=0, minutes=45),
        victim=_by_name("emma.rossi"), attacker_ip=ATTACKER_IPS[2], instance_id="TR-SC3-01"
    )
    _inject_sc3_defense_evasion(
        train_b, when=train_start + timedelta(days=8, hours=4, minutes=10),
        victim=_by_name("claire.benali"), attacker_ip=ATTACKER_IPS[4], instance_id="TR-SC3-02"
    )
    _inject_sc3_defense_evasion(
        train_b, when=train_start + timedelta(days=11, hours=21, minutes=50),
        victim=_by_name("bob.dupont"), attacker_ip=ATTACKER_IPS[3], instance_id="TR-SC3-03"
    )

    train_total, train_anom = _save_split(
        train_b, corpus_dir / "train_corpus.json", corpus_dir / "train_labels.csv"
    )

    # ------------------------------------------------------------------ #
    # 2. HELD-OUT EVALUATION CORPUS (10 later days: 2026-11-01 .. 2026-11-10)
    #    Includes unseen stealth variants to rigorously test generalization!
    # ------------------------------------------------------------------ #
    eval_b = EventBuilder(seed=RANDOM_SEED + 100)
    eval_start = datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)
    for d in range(10):
        _generate_normal_day(eval_b, eval_start + timedelta(days=d))

    # SC1 (4 instances: 2 direct/version + 2 unseen PassRole+Lambda indirect escalations!)
    _inject_sc1_privilege_escalation(
        eval_b, when=eval_start + timedelta(days=1, hours=3, minutes=19),
        victim=_by_name("bob.dupont"), attacker_ip=ATTACKER_IPS[4], instance_id="EV-SC1-01", variant="direct_admin"
    )
    _inject_sc1_privilege_escalation(
        eval_b, when=eval_start + timedelta(days=3, hours=20, minutes=51),
        victim=_by_name("claire.benali"), attacker_ip=ATTACKER_IPS[0], instance_id="EV-SC1-02", variant="policy_version_swap"
    )
    _inject_sc1_privilege_escalation(
        eval_b, when=eval_start + timedelta(days=6, hours=13, minutes=8),
        victim=_by_name("david.chen"), attacker_ip=ATTACKER_IPS[2], instance_id="EV-SC1-03", variant="passrole_lambda"
    )
    _inject_sc1_privilege_escalation(
        eval_b, when=eval_start + timedelta(days=8, hours=22, minutes=21),
        victim=_by_name("emma.rossi"), attacker_ip=ATTACKER_IPS[1], instance_id="EV-SC1-04", variant="passrole_lambda"
    )

    # SC2 (4 instances: 3 full multi-window recon+persistence + 1 pure recon probe!)
    _inject_sc2_recon_persistence(
        eval_b, when=eval_start + timedelta(days=2, hours=1, minutes=34),
        victim=_by_name("emma.rossi"), attacker_ip=ATTACKER_IPS[3], instance_id="EV-SC2-01", recon_only=False
    )
    _inject_sc2_recon_persistence(
        eval_b, when=eval_start + timedelta(days=4, hours=23, minutes=6),
        victim=_by_name("bob.dupont"), attacker_ip=ATTACKER_IPS[1], instance_id="EV-SC2-02", recon_only=False
    )
    _inject_sc2_recon_persistence(
        eval_b, when=eval_start + timedelta(days=7, hours=2, minutes=49),
        victim=_by_name("claire.benali"), attacker_ip=ATTACKER_IPS[4], instance_id="EV-SC2-03", recon_only=False
    )
    _inject_sc2_recon_persistence(
        eval_b, when=eval_start + timedelta(days=9, hours=4, minutes=7),
        victim=_by_name("david.chen"), attacker_ip=ATTACKER_IPS[2], instance_id="EV-SC2-04", recon_only=True
    )

    # SC3 (4 instances: 3 full evasion+backdoor + 1 low-and-slow single-event insider backdoor!)
    _inject_sc3_defense_evasion(
        eval_b, when=eval_start + timedelta(days=1, hours=22, minutes=10),
        victim=_by_name("david.chen"), attacker_ip=ATTACKER_IPS[0], instance_id="EV-SC3-01", stealth_single_event=False
    )
    _inject_sc3_defense_evasion(
        eval_b, when=eval_start + timedelta(days=5, hours=3, minutes=20),
        victim=_by_name("emma.rossi"), attacker_ip=ATTACKER_IPS[3], instance_id="EV-SC3-02", stealth_single_event=False
    )
    _inject_sc3_defense_evasion(
        eval_b, when=eval_start + timedelta(days=7, hours=21, minutes=5),
        victim=_by_name("bob.dupont"), attacker_ip=ATTACKER_IPS[4], instance_id="EV-SC3-03", stealth_single_event=False
    )
    _inject_sc3_defense_evasion(
        eval_b, when=eval_start + timedelta(days=9, hours=14, minutes=50),
        victim=_by_name("claire.benali"), attacker_ip=ATTACKER_IPS[1], instance_id="EV-SC3-04", stealth_single_event=True
    )

    eval_total, eval_anom = _save_split(
        eval_b, corpus_dir / "eval_corpus.json", corpus_dir / "eval_labels.csv"
    )

    # ------------------------------------------------------------------ #
    # 3. SOUTENANCE DEMO FILES (S9 — Output de soutenance exact!)
    # ------------------------------------------------------------------ #
    demo_day = datetime(2026, 11, 20, 0, 0, 0, tzinfo=timezone.utc)

    # File 00: Pure Normal Activity (Step 1 of Soutenance!)
    b_norm = EventBuilder(seed=202601)
    _generate_normal_day(b_norm, demo_day)
    (soutenance_dir / "00_normal_activity.json").write_text(
        json.dumps({"Records": b_norm.records}, indent=2), encoding="utf-8"
    )

    # File 01: Simulated Privilege Escalation Sequence (Step 2 of Soutenance!)
    b_sc1 = EventBuilder(seed=202602)
    # Include brief normal morning context for bob.dupont so timeline shows transition Normal -> Escalation!
    bob = _by_name("bob.dupont")
    for idx, ev_name in enumerate(("GetCallerIdentity", "GetUser", "DescribeInstances")):
        b_sc1.add(
            when=demo_day.replace(hour=9, minute=10, second=20 * idx),
            profile=bob,
            event_name=ev_name,
            event_source="sts.amazonaws.com" if ev_name == "GetCallerIdentity" else ("iam.amazonaws.com" if ev_name == "GetUser" else "ec2.amazonaws.com"),
            mfa=True,
        )
    _inject_sc1_privilege_escalation(
        b_sc1,
        when=demo_day.replace(hour=23, minute=18, second=0),
        victim=bob,
        attacker_ip=ATTACKER_IPS[0],
        instance_id="DEMO-SC1",
        variant="direct_admin",
    )
    (soutenance_dir / "01_sc1_privilege_escalation.json").write_text(
        json.dumps({"Records": b_sc1.records}, indent=2), encoding="utf-8"
    )

    # File 02: Scenario 2 (Reconnaissance + AccessKey persistence)
    b_sc2 = EventBuilder(seed=202603)
    _inject_sc2_recon_persistence(
        b_sc2,
        when=demo_day.replace(hour=2, minute=5, second=0),
        victim=_by_name("claire.benali"),
        attacker_ip=ATTACKER_IPS[1],
        instance_id="DEMO-SC2",
    )
    (soutenance_dir / "02_sc2_recon_persistence.json").write_text(
        json.dumps({"Records": b_sc2.records}, indent=2), encoding="utf-8"
    )

    # File 03: Scenario 3 (Defense evasion + Cross-account backdoor)
    b_sc3 = EventBuilder(seed=202604)
    _inject_sc3_defense_evasion(
        b_sc3,
        when=demo_day.replace(hour=3, minute=40, second=0),
        victim=_by_name("emma.rossi"),
        attacker_ip=ATTACKER_IPS[2],
        instance_id="DEMO-SC3",
    )
    (soutenance_dir / "03_sc3_defense_evasion.json").write_text(
        json.dumps({"Records": b_sc3.records}, indent=2), encoding="utf-8"
    )

    # File 04: Full Mixed Soutenance Day (Normal + all 3 scenarios)
    b_mix = EventBuilder(seed=202605)
    _generate_normal_day(b_mix, demo_day)
    _inject_sc1_privilege_escalation(
        b_mix, when=demo_day.replace(hour=21, minute=15), victim=_by_name("bob.dupont"),
        attacker_ip=ATTACKER_IPS[0], instance_id="MIX-SC1", variant="direct_admin"
    )
    _inject_sc2_recon_persistence(
        b_mix, when=demo_day.replace(hour=2, minute=0), victim=_by_name("claire.benali"),
        attacker_ip=ATTACKER_IPS[1], instance_id="MIX-SC2"
    )
    _inject_sc3_defense_evasion(
        b_mix, when=demo_day.replace(hour=4, minute=15), victim=_by_name("emma.rossi"),
        attacker_ip=ATTACKER_IPS[2], instance_id="MIX-SC3"
    )
    mix_total, mix_anom = _save_split(
        b_mix,
        soutenance_dir / "04_mixed_soutenance_full.json",
        soutenance_dir / "04_mixed_soutenance_labels.csv",
    )

    return {
        "train_events": train_total,
        "train_anomalous_events": train_anom,
        "eval_events": eval_total,
        "eval_anomalous_events": eval_anom,
        "soutenance_normal_events": len(b_norm.records),
        "soutenance_mixed_events": mix_total,
        "soutenance_mixed_anomalies": mix_anom,
    }
