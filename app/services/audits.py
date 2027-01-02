"""Audit lifecycle. Every status change is one conditional UPDATE, so racing processes cannot both win."""

import uuid
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import CursorResult, and_, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.agents.graph import AuditResults, History
from app.config import Settings
from app.db.models import ActionRow, Approval, Audit, AuditEvent, FindingRow, utc_now
from app.db.session import transaction
from app.domain import ActionType, Finding, ProposedAction, sha256_of
from app.llm.base import Usage
from app.memory.history import load_history
from app.observability import AUDITS, FINDINGS
from app.security.untrusted import sanitize

NAMESPACE = uuid.UUID("6f0f2a54-3c53-4f0e-9d8e-0c6f5a1b7d21")


class ConflictError(Exception):
    """The request does not fit the current state."""


class LeaseLostError(Exception):
    """Another worker took over this audit."""


def _changed(db: Session, statement: Any) -> bool:
    result = db.execute(statement.execution_options(synchronize_session=False))
    assert isinstance(result, CursorResult)
    return result.rowcount == 1


# --- Create ---


def create_audit(
    user: str, key: str, account_id: str, regions: list[str], domains: list[str], objective: str
) -> tuple[Audit, bool]:
    """Create an audit, or return the existing one when the same request is sent again."""
    content = {"account_id": account_id, "regions": regions, "domains": domains, "objective": objective}
    audit = Audit(
        id=str(uuid.uuid4()),
        requested_by=user,
        idempotency_key=key,
        request_hash=sha256_of(content),
        **content,
    )
    try:
        with transaction() as db:
            db.add(audit)
            db.flush()
            db.add(AuditEvent(audit_id=audit.id, kind="queued", message="Audit queued", data={}))
        return audit, True
    except IntegrityError:
        # The unique constraint decides, so two identical requests at the same moment are safe too.
        with transaction() as db:
            existing = db.scalars(
                select(Audit).where(Audit.requested_by == user, Audit.idempotency_key == key)
            ).one_or_none()
        if existing is None:
            raise
        if existing.request_hash != audit.request_hash:
            raise ConflictError("This Idempotency-Key was already used for a different request") from None
        return existing, False


# --- Worker lease ---


def claim(audit_id: str, owner: str, status: str, settings: Settings) -> bool:
    """Take the audit for this worker. Fails when another live worker has it or nothing is left to do."""
    now = utc_now()
    waiting = "queued" if status == "running" else status
    free = or_(Audit.lease_until.is_(None), Audit.lease_until < now)
    with transaction() as db:
        return _changed(
            db,
            update(Audit)
            .where(Audit.id == audit_id, Audit.attempts < settings.max_attempts, free, _may_start(now))
            .where(Audit.status.in_({waiting, status}))
            .values(
                status=status,
                lease_owner=owner,
                lease_until=now + timedelta(seconds=settings.worker_lease_seconds),
                attempts=Audit.attempts + 1,
            ),
        )


def _may_start(now: datetime) -> Any:
    """False while a failed audit waits for its next attempt, even if another job for it arrives."""
    return or_(Audit.not_before.is_(None), Audit.not_before <= now)


def renew_lease(audit_id: str, owner: str, settings: Settings) -> bool:
    until = utc_now() + timedelta(seconds=settings.worker_lease_seconds)
    with transaction() as db:
        return _changed(
            db,
            update(Audit).where(Audit.id == audit_id, Audit.lease_owner == owner).values(lease_until=until),
        )


def assert_lease(db: Session, audit_id: str, owner: str) -> None:
    """Lock the audit row and check that this worker still owns it, before writing anything."""
    current = db.scalar(select(Audit.lease_owner).where(Audit.id == audit_id).with_for_update())
    if current != owner:
        raise LeaseLostError(audit_id)


def finish(audit_id: str, owner: str, status: str, settings: Settings) -> None:
    """Leave the worker. ``awaiting_approval`` starts the approval deadline."""
    now = utc_now()
    values: dict[str, Any] = {
        "status": status,
        "lease_owner": None,
        "lease_until": None,
        "not_before": None,
        "error": None,
    }
    if status == "awaiting_approval":
        values |= {"approval_expires_at": now + timedelta(hours=settings.approval_ttl_hours), "attempts": 0}
        message = "Waiting for approval"
    else:
        values["finished_at"] = now
        message = "Audit completed"
    with transaction() as db:
        assert_lease(db, audit_id, owner)
        db.execute(update(Audit).where(Audit.id == audit_id).values(**values))
        db.add(AuditEvent(audit_id=audit_id, kind=status, message=message, data={}))
    AUDITS.labels(status).inc()


def release_after_error(audit_id: str, owner: str, error: str, settings: Settings) -> int | None:
    """Give the audit back after a failed attempt. Returns the seconds until the next one, or None."""
    now = utc_now()
    with transaction() as db:
        audit = db.scalars(select(Audit).where(Audit.id == audit_id).with_for_update()).one()
        if audit.lease_owner != owner:
            return None
        audit.lease_owner = audit.lease_until = None
        audit.error = error[:500]
        retry = audit.attempts < settings.max_attempts
        delay = min(300, 10 * 2 ** (audit.attempts - 1))
        audit.queued_at = audit.not_before = now + timedelta(seconds=delay)
        if not retry:
            _mark_failed(db, audit)
        elif audit.status == "running":
            audit.status = "queued"
        db.add(
            AuditEvent(
                audit_id=audit_id,
                kind="attempt_failed",
                message="The attempt failed and will be repeated" if retry else "The last attempt failed",
                data={"error": error[:200]},
            )
        )
    return delay if retry else None


def _mark_failed(db: Session, audit: Audit) -> None:
    audit.status = "failed"
    audit.finished_at = utc_now()
    audit.lease_owner = audit.lease_until = None
    db.execute(
        update(ActionRow)
        .where(ActionRow.audit_id == audit.id, ActionRow.status.in_(("proposed", "approved")))
        .values(status="expired", result="The audit failed before this fix was run")
    )
    db.execute(
        update(ActionRow)
        .where(ActionRow.audit_id == audit.id, ActionRow.status.in_(("executing", "applied")))
        .values(status="failed", result="Interrupted. Check this resource by hand.")
    )
    db.add(AuditEvent(audit_id=audit.id, kind="failed", message="Audit failed", data={}))
    AUDITS.labels("failed").inc()


# --- Results ---


class AuditStore:
    """Gives the workflow its history and saves its progress."""

    def __init__(self, audit: Audit, owner: str) -> None:
        self._audit_id, self._account_id, self._owner = audit.id, audit.account_id, owner

    def emit(self, kind: str, message: str, **data: Any) -> None:
        event = AuditEvent(audit_id=self._audit_id, kind=kind, message=message, data=sanitize(data))
        with transaction() as db:
            db.add(event)

    def add_usage(self, usage: Usage, cost: float) -> None:
        with transaction() as db:
            db.execute(
                update(Audit)
                .where(Audit.id == self._audit_id)
                .values(
                    input_tokens=Audit.input_tokens + usage.input_tokens,
                    output_tokens=Audit.output_tokens + usage.output_tokens,
                    cost_usd=Audit.cost_usd + cost,
                )
            )

    def history(self) -> History:
        with transaction() as db:
            return load_history(db, self._account_id, self._audit_id)

    def save_results(self, results: AuditResults) -> int:
        """Save everything in one transaction. Repeating it after a crash changes nothing."""
        with transaction() as db:
            assert_lease(db, self._audit_id, self._owner)
            audit = db.get_one(Audit, self._audit_id)
            if audit.results_at is None:
                for position, finding in enumerate(results.findings, start=1):
                    self._add_finding(db, results, finding, position)
                audit.summary = results.summary
                audit.coverage = [c.model_dump(mode="json") for c in results.coverage]
                audit.resolved_count = len(results.resolved)
                audit.results_at = utc_now()
                message = f"Report ready with {len(results.findings)} findings"
                db.add(AuditEvent(audit_id=audit.id, kind="report_ready", message=message, data={}))
                db.flush()
                for finding in results.findings:
                    FINDINGS.labels(finding.check_id, finding.severity.value).inc()
            query = select(func.count()).select_from(ActionRow).where(ActionRow.audit_id == audit.id)
            return db.scalar(query) or 0

    def _add_finding(self, db: Session, results: AuditResults, finding: Finding, position: int) -> None:
        key = finding.fingerprint
        finding_id = str(uuid.uuid5(NAMESPACE, f"{self._audit_id}:{key}"))
        status = results.statuses[key]
        fields = finding.model_dump(mode="json", exclude={"action"})
        # The database gets the same cleaned values as the model. Exact values live in the action only.
        fields["evidence"], fields["context"] = sanitize(fields["evidence"]), sanitize(fields["context"])
        db.add(
            FindingRow(
                id=finding_id,
                audit_id=self._audit_id,
                position=position,
                fingerprint=key,
                status=status,
                explanation=results.explanations[key].model_dump(mode="json"),
                **fields,
            )
        )
        db.flush()
        if finding.action and status != "accepted":
            action = finding.action
            db.add(
                ActionRow(
                    id=str(uuid.uuid5(NAMESPACE, f"{finding_id}:action")),
                    audit_id=self._audit_id,
                    finding_id=finding_id,
                    digest=action.digest(self._audit_id, key),
                    **action.model_dump(mode="json"),
                )
            )


def to_finding(row: FindingRow, action: ActionRow | None = None) -> Finding:
    fields = {name: getattr(row, name) for name in Finding.model_fields if name != "action"}
    return Finding.model_validate(fields | {"action": to_action(action) if action else None})


def to_action(row: ActionRow) -> ProposedAction:
    fields = {name: getattr(row, name) for name in ProposedAction.model_fields}
    return ProposedAction.model_validate(fields | {"action_type": ActionType(row.action_type)})


# --- Approval ---


def approve(
    audit_id: str, approver: str, selected: dict[str, str], comment: str, four_eyes: bool
) -> tuple[str, int]:
    """Record one decision for the whole audit. Returns the new status and the number of approved fixes.

    ``selected`` maps action IDs to the digests the approver saw. Everything else is rejected.
    """
    now = utc_now()
    with transaction() as db:
        new_status = "remediating" if selected else "completed"
        # This single UPDATE decides the race between two approvers.
        won = _changed(
            db,
            update(Audit)
            .where(Audit.id == audit_id, Audit.status == "awaiting_approval", Audit.approval_expires_at > now)
            .values(
                status=new_status,
                queued_at=now,
                attempts=0,
                not_before=None,
                finished_at=None if selected else now,
            ),
        )
        if not won:
            raise ConflictError("This audit is not waiting for approval")
        audit = db.get_one(Audit, audit_id)
        if four_eyes and audit.requested_by == approver:
            raise PermissionError("The person who started the audit cannot approve its fixes")
        actions = {a.id: a for a in db.scalars(select(ActionRow).where(ActionRow.audit_id == audit_id))}
        for action_id, digest in selected.items():
            if action_id not in actions:
                raise ConflictError(f"Unknown action {action_id}")
            if actions[action_id].digest != digest:
                raise ConflictError(f"The digest for action {action_id} does not match")
        for action in actions.values():
            action.status = "approved" if action.id in selected else "rejected"
        db.add(Approval(audit_id=audit_id, approver=approver, approved=selected, comment=comment))
        message = f"{len(selected)} of {len(actions)} fixes approved"
        db.add(AuditEvent(audit_id=audit_id, kind="decided", message=message, data={"approver": approver}))
    return new_status, len(selected)


# --- Recovery ---


def sweep(settings: Settings) -> tuple[list[str], list[str]]:
    """Find work that was lost. Returns audits to run again and remediations to run again."""
    now = utc_now()
    stale = now - timedelta(seconds=settings.queue_grace_seconds)
    no_lease = and_(Audit.lease_until.is_(None), Audit.queued_at < stale)
    abandoned = or_(no_lease, Audit.lease_until < now)
    with transaction() as db:
        expired = db.scalars(
            select(Audit)
            .where(Audit.status == "awaiting_approval", Audit.approval_expires_at <= now)
            .with_for_update(skip_locked=True)
        ).all()
        for audit in expired:
            audit.status, audit.finished_at = "completed", now
            db.execute(
                update(ActionRow)
                .where(ActionRow.audit_id == audit.id, ActionRow.status == "proposed")
                .values(status="expired", result="Nobody approved this in time")
            )
            message = "The approval deadline passed. Nothing was changed."
            db.add(AuditEvent(audit_id=audit.id, kind="approval_expired", message=message, data={}))

        lost = db.scalars(
            select(Audit)
            .where(Audit.status.in_(("queued", "running", "remediating")), abandoned)
            .with_for_update(skip_locked=True)
            .limit(100)
        ).all()
        audits: list[str] = []
        remediations: list[str] = []
        for audit in lost:
            if audit.attempts >= settings.max_attempts:
                audit.error = audit.error or "The worker stopped unexpectedly too many times"
                _mark_failed(db, audit)
            else:
                audit.queued_at = now
                (remediations if audit.status == "remediating" else audits).append(audit.id)
    return audits, remediations
