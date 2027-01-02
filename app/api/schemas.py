"""Request and response bodies."""

import re
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

from app.domain import Domain

REGION = re.compile(r"[a-z]{2}(-[a-z]+)+-\d")
MAX_EXCEPTION_DAYS = 365


def _region(value: str) -> str:
    if not REGION.fullmatch(value):
        raise ValueError("not an AWS region name")
    return value


def _unique[T](values: list[T]) -> list[T]:
    return list(dict.fromkeys(values))


def _exception_end(value: datetime) -> datetime:
    value = value if value.tzinfo else value.replace(tzinfo=UTC)
    now = datetime.now(UTC)
    if not now < value <= now + timedelta(days=MAX_EXCEPTION_DAYS):
        raise ValueError(f"must be in the future and at most {MAX_EXCEPTION_DAYS} days away")
    return value


AccountId = Annotated[str, StringConstraints(pattern=r"^\d{12}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Fingerprint = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AuditRequest(Strict):
    account_id: AccountId
    regions: Annotated[
        list[Annotated[str, AfterValidator(_region)]],
        Field(min_length=1, max_length=40),
        AfterValidator(_unique),
    ]
    domains: Annotated[list[Domain], Field(min_length=1), AfterValidator(_unique)] = list(Domain)
    objective: str = Field(default="", max_length=500)
    """Optional goal in plain words. The planner uses it to choose what to inspect."""


class Row(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class AuditOut(Row):
    id: str
    account_id: str
    regions: list[str]
    domains: list[str]
    objective: str
    status: str
    requested_by: str
    summary: str | None
    coverage: list[dict[str, Any]]
    resolved_count: int
    error: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    created_at: datetime
    results_at: datetime | None
    approval_expires_at: datetime | None
    finished_at: datetime | None


class FindingOut(Row):
    id: str
    position: int
    fingerprint: str
    status: str
    check_id: str
    title: str
    domain: str
    severity: str
    risk_score: int
    cis: str | None
    region: str
    resource_id: str
    resource_arn: str
    evidence: dict[str, Any]
    context: dict[str, Any]
    manual_steps: list[str]
    explanation: dict[str, Any]


class FindingPage(BaseModel):
    items: list[FindingOut]
    next_after: int | None
    """Pass this as ``after`` to get the next page. Null on the last page."""


class ActionOut(Row):
    id: str
    finding_id: str
    action_type: str
    region: str
    resource_arn: str
    params: dict[str, str]
    summary: str
    impact: str
    rollback: str
    digest: str
    status: str
    result: str | None


class ApprovedAction(Strict):
    action_id: str = Field(max_length=36)
    digest: Digest


class ApprovalRequest(Strict):
    actions: list[ApprovedAction] = Field(max_length=500)
    """Fixes to run. An empty list rejects everything."""
    comment: str = Field(default="", max_length=1000)


class ApprovalOut(BaseModel):
    status: str
    approved: int


class ChatRequest(Strict):
    question: str = Field(min_length=3, max_length=1000)


class ChatOut(BaseModel):
    answer: str
    answered: bool
    findings: list[dict[str, str]]
    citations: list[dict[str, str]]


class ExceptionRequest(Strict):
    fingerprint: Fingerprint
    reason: str = Field(min_length=10, max_length=1000)
    expires_at: Annotated[datetime, AfterValidator(_exception_end)]


class ExceptionOut(Row):
    id: str
    account_id: str
    fingerprint: str
    reason: str
    created_by: str
    created_at: datetime
    expires_at: datetime
