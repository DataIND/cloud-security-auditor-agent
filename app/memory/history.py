"""Long-term memory: what earlier audits found and which risks people accepted."""

import uuid
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents.graph import History
from app.checks.catalog import was_assessed
from app.db.models import Audit, FindingRow, RiskException, utc_now
from app.domain import Coverage


def load_history(db: Session, account_id: str, audit_id: str) -> History:
    """The latest known state of every problem, not just the previous audit.

    An earlier audit may have covered fewer areas or regions. So a problem stays open until an audit that
    really looked at the same place did not find it.
    """
    audits = db.scalars(
        select(Audit)
        .where(Audit.account_id == account_id, Audit.id != audit_id, Audit.results_at.is_not(None))
        .order_by(Audit.results_at.desc())
        .limit(20)
    ).all()
    rows = db.execute(
        select(FindingRow.audit_id, FindingRow.fingerprint, FindingRow.check_id, FindingRow.region).where(
            FindingRow.audit_id.in_([audit.id for audit in audits])
        )
    )
    found: dict[str, dict[str, tuple[str, str]]] = {audit.id: {} for audit in audits}
    for owner, fingerprint, check_id, region in rows:
        found[owner][fingerprint] = (check_id, region)
    previous: dict[str, tuple[str, str]] = {}
    newer: list[tuple[list[Coverage], list[str]]] = []
    for audit in audits:
        for fingerprint, (check_id, region) in found[audit.id].items():
            gone = any(was_assessed(check_id, region, coverage, regions) for coverage, regions in newer)
            if fingerprint not in previous and not gone:
                previous[fingerprint] = (check_id, region)
        newer.append(([Coverage.model_validate(c) for c in audit.coverage], audit.regions))
    accepted = {e.fingerprint: e.reason for e in active_exceptions(db, account_id)}
    return History(previous=previous, accepted=accepted)


def active_exceptions(db: Session, account_id: str) -> list[RiskException]:
    return list(
        db.scalars(
            select(RiskException)
            .where(
                RiskException.account_id == account_id,
                RiskException.revoked_at.is_(None),
                RiskException.expires_at > utc_now(),
            )
            .order_by(RiskException.created_at)
        )
    )


def finding_exists(db: Session, account_id: str, fingerprint: str) -> bool:
    query = (
        select(func.count())
        .select_from(FindingRow)
        .where(FindingRow.account_id == account_id, FindingRow.fingerprint == fingerprint)
    )
    return bool(db.scalar(query))


def add_exception(
    db: Session, account_id: str, fingerprint: str, reason: str, created_by: str, expires_at: datetime
) -> RiskException:
    exception = RiskException(
        id=str(uuid.uuid4()),
        account_id=account_id,
        fingerprint=fingerprint,
        reason=reason,
        created_by=created_by,
        expires_at=expires_at,
    )
    db.add(exception)
    return exception
