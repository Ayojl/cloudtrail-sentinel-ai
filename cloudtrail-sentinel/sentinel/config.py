"""Central configuration and domain taxonomies for CloudTrail Sentinel (PROJET 13)."""

from __future__ import annotations

import ipaddress
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
SOUTENANCE_DIR = DATA_DIR / "soutenance"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DOCS_FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"

RANDOM_SEED: int = 42
DEFAULT_WINDOW_MINUTES: int = int(os.getenv("SENTINEL_WINDOW_MINUTES", "15"))
DEFAULT_ALERT_THRESHOLD: float = float(os.getenv("SENTINEL_ALERT_THRESHOLD", "50.0"))

AWS_ACCOUNT_ID = "123456789012"
EXTERNAL_ATTACKER_ACCOUNT = "999888777666"

# Corporate trusted IP ranges (simulated enterprise office + VPN + AWS internal services)
CORPORATE_CIDRS: tuple[str, ...] = (
    "198.51.100.0/24",
    "203.0.113.0/24",
    "192.0.2.0/28",
)
TRUSTED_SERVICE_SOURCES: frozenset[str] = frozenset(
    {
        "AWS Internal",
        "cloudformation.amazonaws.com",
        "ssm.amazonaws.com",
        "lambda.amazonaws.com",
        "signin.amazonaws.com",
    }
)

BUSINESS_HOURS_START = 8   # 08:00 UTC inclusive
BUSINESS_HOURS_END = 19    # 19:00 UTC exclusive

# Official AWS CloudTrail IAM & CloudTrail event taxonomies
IAM_RECON_EVENTS: frozenset[str] = frozenset(
    {
        "ListUsers",
        "ListRoles",
        "ListGroups",
        "ListPolicies",
        "ListAccessKeys",
        "ListAttachedUserPolicies",
        "ListAttachedRolePolicies",
        "ListUserPolicies",
        "ListRolePolicies",
        "GetUser",
        "GetRole",
        "GetPolicy",
        "GetPolicyVersion",
        "GetAccountAuthorizationDetails",
        "GetAccountSummary",
        "GenerateCredentialReport",
    }
)

IAM_WRITE_EVENTS: frozenset[str] = frozenset(
    {
        "CreateUser",
        "DeleteUser",
        "CreateLoginProfile",
        "UpdateLoginProfile",
        "CreateAccessKey",
        "DeleteAccessKey",
        "UpdateAccessKey",
        "AddUserToGroup",
        "AttachUserPolicy",
        "AttachRolePolicy",
        "AttachGroupPolicy",
        "PutUserPolicy",
        "PutRolePolicy",
        "PutGroupPolicy",
        "CreatePolicy",
        "CreatePolicyVersion",
        "SetDefaultPolicyVersion",
        "CreateRole",
        "UpdateAssumeRolePolicy",
        "DeactivateMFADevice",
        "DeleteVirtualMFADevice",
        "PassRole",
    }
)

PRIVILEGE_ESCALATION_EVENTS: frozenset[str] = frozenset(
    {
        "AttachUserPolicy",
        "AttachRolePolicy",
        "AttachGroupPolicy",
        "PutUserPolicy",
        "PutRolePolicy",
        "PutGroupPolicy",
        "CreatePolicyVersion",
        "SetDefaultPolicyVersion",
        "AddUserToGroup",
        "PassRole",
    }
)

CREDENTIAL_PERSISTENCE_EVENTS: frozenset[str] = frozenset(
    {
        "CreateAccessKey",
        "CreateLoginProfile",
        "UpdateLoginProfile",
        "CreateUser",
        "UpdateAssumeRolePolicy",
    }
)

LOGGING_TAMPER_EVENTS: frozenset[str] = frozenset(
    {
        "StopLogging",
        "DeleteTrail",
        "UpdateTrail",
        "PutEventSelectors",
    }
)

PRIVILEGED_POLICY_KEYWORDS: tuple[str, ...] = (
    "AdministratorAccess",
    "PowerUserAccess",
    "IAMFullAccess",
    "AWSAdministratorAccess",
)


def is_corporate_ip(ip_str: str | None) -> bool:
    """Return True if ip_str belongs to corporate CIDRs or trusted AWS internal services."""
    if not ip_str:
        return False
    if ip_str in TRUSTED_SERVICE_SOURCES or ip_str.endswith(".amazonaws.com"):
        return True
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return any(addr in ipaddress.ip_network(cidr) for cidr in CORPORATE_CIDRS)


def is_off_hours(hour_utc: int) -> bool:
    """Return True when UTC hour is outside standard business hours [08:00, 19:00)."""
    return hour_utc < BUSINESS_HOURS_START or hour_utc >= BUSINESS_HOURS_END
