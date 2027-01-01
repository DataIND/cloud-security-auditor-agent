"""Core types shared by every layer. Nothing here imports AWS, a database or an LLM."""

import hashlib
import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Severity(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Domain(StrEnum):
    S3 = "s3"
    NETWORK = "network"
    IAM = "iam"
    LOGGING = "logging"


class ActionType(StrEnum):
    S3_BLOCK_PUBLIC_ACCESS = "s3_block_public_access"
    SG_REVOKE_INGRESS = "sg_revoke_ingress"
    IAM_DEACTIVATE_KEY = "iam_deactivate_key"
    CLOUDTRAIL_START_LOGGING = "cloudtrail_start_logging"


class CoverageStatus(StrEnum):
    ASSESSED = "assessed"
    PARTIAL = "partial"
    NOT_ASSESSED = "not_assessed"


def sha256_of(payload: dict[str, Any]) -> str:
    """SHA-256 of a canonical JSON form, so equal content always gives an equal digest."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


class ProposedAction(BaseModel):
    """One exact change. Everything that affects what gets executed is covered by the digest."""

    action_type: ActionType
    account_id: str
    region: str
    resource_arn: str
    params: dict[str, str]
    summary: str
    impact: str
    rollback: str

    def digest(self, audit_id: str, finding_fingerprint: str) -> str:
        return sha256_of(
            {
                "audit_id": audit_id,
                "finding": finding_fingerprint,
                "action_type": self.action_type.value,
                "account_id": self.account_id,
                "region": self.region,
                "resource_arn": self.resource_arn,
                "params": self.params,
            }
        )


class Finding(BaseModel):
    check_id: str
    title: str
    domain: Domain
    severity: Severity
    risk_score: int = Field(ge=0, le=100)
    cis: str | None
    account_id: str
    region: str
    resource_id: str
    resource_arn: str
    evidence: dict[str, Any]
    """Facts read from AWS that prove the finding."""
    context: dict[str, Any] = Field(default_factory=dict)
    """Extra facts gathered by an investigating agent. Never changes the verdict."""
    manual_steps: list[str] = Field(default_factory=list)
    action: ProposedAction | None = None

    @property
    def fingerprint(self) -> str:
        """Stable identity of this problem, used to compare audits over time."""
        return sha256_of(
            {
                "account": self.account_id,
                "region": self.region,
                "check": self.check_id,
                "resource": self.resource_arn,
            }
        )[:32]


class Coverage(BaseModel):
    """What one check managed to look at. Gaps are reported, never counted as passes."""

    check_id: str
    region: str
    status: CoverageStatus
    evaluated: int = 0
    reasons: list[str] = Field(default_factory=list)


class CheckResult(BaseModel):
    findings: list[Finding] = Field(default_factory=list)
    coverage: list[Coverage] = Field(default_factory=list)

    def merge(self, other: "CheckResult") -> None:
        self.findings.extend(other.findings)
        self.coverage.extend(other.coverage)


def coverage_for(check_id: str, region: str, evaluated: int, gaps: list[str]) -> Coverage:
    """Derive the coverage status from how many resources were read and what was missing."""
    if not gaps:
        status = CoverageStatus.ASSESSED
    elif evaluated:
        status = CoverageStatus.PARTIAL
    else:
        status = CoverageStatus.NOT_ASSESSED
    return Coverage(check_id=check_id, region=region, status=status, evaluated=evaluated, reasons=gaps)
