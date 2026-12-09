"""Deterministic Heuristic Rule Baseline (PROJET 13 — S3).

Implements 8 explicit signature & context rules over AWS CloudTrail events and
aggregates scores (0..100) and human-readable investigation clues per
`(identity, temporal_window)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from sentinel.config import DEFAULT_ALERT_THRESHOLD
from sentinel.schemas import InvestigationClue


@dataclass(frozen=True)
class RuleHit:
    code: str
    title: str
    detail: str
    score: float
    event_ids: list[str]
    first_hit_time: pd.Timestamp


def evaluate_baseline_on_windows(
    events_df: pd.DataFrame,
    windows_df: pd.DataFrame,
    *,
    threshold: float = DEFAULT_ALERT_THRESHOLD,
) -> dict[str, dict[str, Any]]:
    """Evaluate heuristic baseline rules for every behavioral window.

    Returns a mapping `window_id -> {score, flagged, rules, clues, first_alert_time}`.
    """
    results: dict[str, dict[str, Any]] = {}
    if windows_df.empty:
        return results

    events_by_win = {
        win_id: grp.sort_values("event_time")
        for win_id, grp in events_df.groupby("window_id", sort=False)
    }

    for _, wrow in windows_df.iterrows():
        win_id = str(wrow["window_id"])
        grp = events_by_win.get(win_id)
        hits: list[RuleHit] = []

        if grp is not None and not grp.empty:
            # R01 — Managed Administrator Policy Attachment
            r01 = grp[(grp["admin_policy_ref"] == 1) & (grp["is_error"] == 0)]
            if not r01.empty:
                hits.append(
                    RuleHit(
                        code="R01_ADMIN_POLICY",
                        title="Attachement d'une politique gérée Administrateur",
                        detail=(
                            f"{len(r01)} appel(s) attachant une politique critique "
                            f"({', '.join(r01['event_name'].unique())})."
                        ),
                        score=76.0,
                        event_ids=r01["event_id"].tolist(),
                        first_hit_time=r01["event_time"].min(),
                    )
                )

            # R02 — Wildcard IAM Policy Document (Action='*' / 'iam:*' & Resource='*')
            r02 = grp[(grp["wildcard_grant"] == 1) & (grp["is_error"] == 0)]
            if not r02.empty:
                hits.append(
                    RuleHit(
                        code="R02_WILDCARD_POLICY",
                        title="Politique IAM permissive avec jokers (Action/Resource '*')",
                        detail=(
                            f"Document JSON accordant des privilèges globaux via "
                            f"{', '.join(r02['event_name'].unique())}."
                        ),
                        score=72.0,
                        event_ids=r02["event_id"].tolist(),
                        first_hit_time=r02["event_time"].min(),
                    )
                )

            # R03 — Default Policy Version Swap
            r03 = grp[(grp["event_name"] == "SetDefaultPolicyVersion") & (grp["is_error"] == 0)]
            if not r03.empty:
                hits.append(
                    RuleHit(
                        code="R03_POLICY_VERSION_SWAP",
                        title="Activation d'une version de politique par défaut",
                        detail="Appel SetDefaultPolicyVersion susceptible d'élever silencieusement les droits.",
                        score=64.0,
                        event_ids=r03["event_id"].tolist(),
                        first_hit_time=r03["event_time"].min(),
                    )
                )

            # R04 — Cross-Identity Credential / AccessKey Creation
            r04 = grp[
                (grp["event_name"].isin(["CreateAccessKey", "CreateLoginProfile", "UpdateLoginProfile"]))
                & (grp["cross_identity_write"] == 1)
                & (grp["is_error"] == 0)
            ]
            if not r04.empty:
                targets = [str(t) for t in r04["target_entity"].dropna().unique()]
                hits.append(
                    RuleHit(
                        code="R04_CROSS_USER_KEY",
                        title="Création d'identifiants permanents sur une autre identité",
                        detail=(
                            f"{wrow['identity_name']} a créé une clé/profil d'accès pour "
                            f"{', '.join(targets) or 'un tiers'}."
                        ),
                        score=70.0,
                        event_ids=r04["event_id"].tolist(),
                        first_hit_time=r04["event_time"].min(),
                    )
                )

            # R05 — External or Wildcard AssumeRole Trust Policy
            r05 = grp[(grp["external_trust"] == 1) & (grp["is_error"] == 0)]
            if not r05.empty:
                hits.append(
                    RuleHit(
                        code="R05_EXTERNAL_TRUST",
                        title="Ouverture de relation de confiance AssumeRole externe/publique",
                        detail="Modification de politique de confiance autorisant un compte AWS tiers ou '*'.",
                        score=80.0,
                        event_ids=r05["event_id"].tolist(),
                        first_hit_time=r05["event_time"].min(),
                    )
                )

            # R06 — CloudTrail Logging Tampering
            r06 = grp[(grp["logging_tamper"] == 1) & (grp["is_error"] == 0)]
            if not r06.empty:
                hits.append(
                    RuleHit(
                        code="R06_CLOUDTRAIL_TAMPER",
                        title="Sabotage ou arrêt de la journalisation CloudTrail",
                        detail=f"Action critique détectée sur CloudTrail : {', '.join(r06['event_name'].unique())}.",
                        score=92.0,
                        event_ids=r06["event_id"].tolist(),
                        first_hit_time=r06["event_time"].min(),
                    )
                )

            # R07 — Console Brute-Force or External Login without MFA
            failed_logins = grp[grp["failed_login"] == 1]
            ext_no_mfa_login = grp[
                (grp["event_name"] == "ConsoleLogin")
                & (grp["failed_login"] == 0)
                & (grp["no_mfa"] == 1)
                & (grp["external_ip"] == 1)
            ]
            if len(failed_logins) >= 2 or not ext_no_mfa_login.empty:
                ev_subset = pd.concat([failed_logins, ext_no_mfa_login]).drop_duplicates(subset=["event_id"])
                hits.append(
                    RuleHit(
                        code="R07_SUSPICIOUS_LOGIN",
                        title="Authentification Console suspecte (échecs répétés ou sans MFA hors réseau)",
                        detail=(
                            f"{len(failed_logins)} échec(s) ConsoleLogin et "
                            f"{len(ext_no_mfa_login)} connexion(s) sans MFA depuis IP externe."
                        ),
                        score=60.0,
                        event_ids=ev_subset["event_id"].tolist(),
                        first_hit_time=ev_subset["event_time"].min(),
                    )
                )

        if not hits:
            results[win_id] = {
                "score": 0.0,
                "flagged": False,
                "rules": [],
                "clues": [],
                "first_alert_time": None,
            }
            continue

        # Combine primary rule score + bounded multi-rule & contextual bonuses
        max_hit = max(h.score for h in hits)
        multi_bonus = 6.0 * (len(hits) - 1)
        ctx_bonus = 0.0
        if float(wrow["external_ip_ratio"]) > 0.0:
            ctx_bonus += 7.0
        if float(wrow["off_hours_ratio"]) > 0.0:
            ctx_bonus += 5.0

        final_score = round(min(100.0, max_hit + multi_bonus + ctx_bonus), 2)
        clues = [
            InvestigationClue(
                source="baseline_rule",
                code=h.code,
                title=h.title,
                detail=h.detail,
                impact_score=round(min(100.0, h.score), 1),
                related_event_ids=h.event_ids[:10],
            )
            for h in sorted(hits, key=lambda x: x.score, reverse=True)
        ]

        results[win_id] = {
            "score": final_score,
            "flagged": final_score >= threshold,
            "rules": [h.code for h in hits],
            "clues": clues,
            "first_alert_time": min(h.first_hit_time for h in hits),
        }

    return results
