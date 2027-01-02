"""Database tables."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator

Json = JSON().with_variant(JSONB(), "postgresql")
BigId = BigInteger().with_variant(Integer(), "sqlite")

AUDIT_STATUSES = ("queued", "running", "awaiting_approval", "remediating", "completed", "failed")
ACTION_STATUSES = (
    "proposed",
    "approved",
    "rejected",
    "expired",
    "executing",
    "applied",
    "succeeded",
    "failed",
    "skipped",
)


def utc_now() -> datetime:
    return datetime.now(UTC)


class UtcDateTime(TypeDecorator[datetime]):
    """Always returns aware UTC times, including on SQLite, which stores none."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        return value.replace(tzinfo=UTC) if value is not None and value.tzinfo is None else value


class Base(DeclarativeBase):
    type_annotation_map = {datetime: UtcDateTime, dict: Json, list: Json}


class Audit(Base):
    __tablename__ = "audits"
    __table_args__ = (
        UniqueConstraint("requested_by", "idempotency_key"),
        CheckConstraint(f"status IN {AUDIT_STATUSES}", name="ck_audits_status"),
        Index("ix_audits_account_created", "account_id", "created_at"),
        Index("ix_audits_status_lease", "status", "lease_until"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    account_id: Mapped[str] = mapped_column(String(12))
    regions: Mapped[list]
    domains: Mapped[list]
    objective: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(20), default="queued")
    requested_by: Mapped[str] = mapped_column(String(200))
    idempotency_key: Mapped[str] = mapped_column(String(200))
    request_hash: Mapped[str] = mapped_column(String(64))

    summary: Mapped[str | None] = mapped_column(Text)
    coverage: Mapped[list] = mapped_column(default=list)
    resolved_count: Mapped[int] = mapped_column(default=0)
    error: Mapped[str | None] = mapped_column(Text)

    input_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    output_tokens: Mapped[int] = mapped_column(BigInteger, default=0)
    cost_usd: Mapped[float] = mapped_column(Numeric(12, 6, asdecimal=False), default=0)

    attempts: Mapped[int] = mapped_column(default=0)
    lease_owner: Mapped[str | None] = mapped_column(String(36))
    lease_until: Mapped[datetime | None]
    not_before: Mapped[datetime | None]
    """Earliest time of the next attempt after a failure."""
    queued_at: Mapped[datetime] = mapped_column(default=utc_now)
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    results_at: Mapped[datetime | None]
    approval_expires_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class FindingRow(Base):
    __tablename__ = "findings"
    __table_args__ = (
        UniqueConstraint("audit_id", "fingerprint"),
        Index("ix_findings_page", "audit_id", "position"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    audit_id: Mapped[str] = mapped_column(ForeignKey("audits.id", ondelete="CASCADE"))
    position: Mapped[int]
    """Rank by risk, starting at 1. Also used as the page cursor."""
    fingerprint: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(20))
    check_id: Mapped[str] = mapped_column(String(50))
    title: Mapped[str] = mapped_column(Text)
    domain: Mapped[str] = mapped_column(String(20))
    severity: Mapped[str] = mapped_column(String(20))
    risk_score: Mapped[int]
    cis: Mapped[str | None] = mapped_column(String(20))
    account_id: Mapped[str] = mapped_column(String(12))
    region: Mapped[str] = mapped_column(String(30))
    resource_id: Mapped[str] = mapped_column(Text)
    resource_arn: Mapped[str] = mapped_column(Text)
    evidence: Mapped[dict]
    context: Mapped[dict]
    manual_steps: Mapped[list]
    explanation: Mapped[dict]


class ActionRow(Base):
    __tablename__ = "actions"
    __table_args__ = (
        CheckConstraint(f"status IN {ACTION_STATUSES}", name="ck_actions_status"),
        Index("ix_actions_audit", "audit_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    audit_id: Mapped[str] = mapped_column(ForeignKey("audits.id", ondelete="CASCADE"))
    finding_id: Mapped[str] = mapped_column(ForeignKey("findings.id", ondelete="CASCADE"), unique=True)
    action_type: Mapped[str] = mapped_column(String(40))
    account_id: Mapped[str] = mapped_column(String(12))
    region: Mapped[str] = mapped_column(String(30))
    resource_arn: Mapped[str] = mapped_column(Text)
    params: Mapped[dict]
    summary: Mapped[str] = mapped_column(Text)
    impact: Mapped[str] = mapped_column(Text)
    rollback: Mapped[str] = mapped_column(Text)
    digest: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), default="proposed")
    result: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now)


class Approval(Base):
    """The decision, kept separately from the actions so that it can prove what was approved."""

    __tablename__ = "approvals"

    audit_id: Mapped[str] = mapped_column(ForeignKey("audits.id", ondelete="CASCADE"), primary_key=True)
    approver: Mapped[str] = mapped_column(String(200))
    approved: Mapped[dict]
    """Action ID to the approved digest."""
    comment: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utc_now)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    __table_args__ = (Index("ix_audit_events_audit", "audit_id", "id"),)

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    audit_id: Mapped[str] = mapped_column(ForeignKey("audits.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(40))
    message: Mapped[str] = mapped_column(Text)
    data: Mapped[dict]
    created_at: Mapped[datetime] = mapped_column(default=utc_now)


class RiskException(Base):
    """A finding somebody decided to live with until a given date."""

    __tablename__ = "risk_exceptions"
    __table_args__ = (Index("ix_risk_exceptions_account", "account_id", "fingerprint"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    account_id: Mapped[str] = mapped_column(String(12))
    fingerprint: Mapped[str] = mapped_column(String(32))
    reason: Mapped[str] = mapped_column(Text)
    created_by: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    expires_at: Mapped[datetime]
    revoked_at: Mapped[datetime | None]


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    __table_args__ = (Index("ix_chat_messages_audit", "audit_id", "user_id", "id"),)

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    audit_id: Mapped[str] = mapped_column(ForeignKey("audits.id", ondelete="CASCADE"))
    user_id: Mapped[str] = mapped_column(String(200))
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    answered: Mapped[bool]
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
