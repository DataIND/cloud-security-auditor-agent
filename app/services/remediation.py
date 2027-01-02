"""Runs approved fixes and confirms the result.

Before each change the resource is scanned again. The change only happens if the same problem still exists
and the fix it needs is exactly the one that was approved.
"""

import time
from collections.abc import Callable

import structlog
from sqlalchemy import select

from app.checks.catalog import CHECKS
from app.checks.runner import run_domain
from app.config import Settings
from app.db.models import ActionRow, Approval, Audit, AuditEvent, FindingRow
from app.db.session import transaction
from app.domain import CheckResult, CoverageStatus
from app.observability import ACTIONS
from app.services.audits import assert_lease, to_action
from app.tools.aws import AwsReadError, AwsSession
from app.tools.remediation import apply_action

log = structlog.get_logger()


class ApprovedRemediator:
    def __init__(
        self,
        settings: Settings,
        audit: Audit,
        owner: str,
        session: Callable[[], AwsSession],
        retry_seconds: float = 5,
    ) -> None:
        self._settings, self._audit, self._owner = settings, audit, owner
        self._session = session
        self._retry_seconds = retry_seconds

    def _load(self, statuses: tuple[str, ...]) -> list[tuple[ActionRow, FindingRow]]:
        with transaction() as db:
            rows = db.execute(
                select(ActionRow, FindingRow)
                .join(FindingRow, FindingRow.id == ActionRow.finding_id)
                .where(ActionRow.audit_id == self._audit.id, ActionRow.status.in_(statuses))
                .order_by(FindingRow.position)
            )
            return [(action, finding) for action, finding in rows]

    def _set(self, action: ActionRow, status: str, result: str) -> None:
        with transaction() as db:
            assert_lease(db, self._audit.id, self._owner)
            row = db.get_one(ActionRow, action.id)
            row.status, row.result = status, result
            db.add(
                AuditEvent(
                    audit_id=self._audit.id,
                    kind=f"fix_{status}",
                    message=f"{action.action_type}: {result}",
                    data={"action_id": action.id},
                )
            )
        if status in {"succeeded", "failed", "skipped"}:
            ACTIONS.labels(action.action_type, status).inc()

    def _scan(self, finding: FindingRow) -> CheckResult:
        """Scan again only the resource of this finding, so an unreadable neighbour cannot block it."""
        regions = self._audit.regions if finding.region == "global" else [finding.region]
        only = finding.resource_id.split("/")[0]
        return run_domain(self._session(), CHECKS[finding.check_id].domain, regions, self._settings, only)

    def execute(self) -> None:
        """Apply each approved fix. One failure does not stop the others."""
        with transaction() as db:
            approval = db.get_one(Approval, self._audit.id)
        # "executing" means a worker stopped in the middle. Every fix is safe to repeat.
        for action, finding in self._load(("approved", "executing")):
            try:
                self._execute_one(action, finding, approval.approved.get(action.id))
            except AwsReadError as exc:
                self._set(action, "failed", f"AWS refused: {exc}")

    def _execute_one(self, action: ActionRow, finding: FindingRow, approved_digest: str | None) -> None:
        proposed = to_action(action)
        if proposed.digest(self._audit.id, finding.fingerprint) != approved_digest:
            self._set(action, "failed", "Not run: it differs from what was approved")
            return
        current = self._scan(finding)
        match = next((f for f in current.findings if f.fingerprint == finding.fingerprint), None)
        if match is None:
            if action.status == "executing":
                # An earlier worker stopped right after the change, before it could write that down.
                self._set(action, "applied", "Applied before an interruption, waiting for the new scan")
            elif self._gap(current, finding):
                self._set(action, "failed", "Not run: the resource could not be checked first")
            else:
                self._set(action, "skipped", "Not needed: the problem is already gone")
            return
        if match.action is None or match.action.digest(self._audit.id, match.fingerprint) != approved_digest:
            self._set(action, "failed", "Not run: the resource changed after the approval")
            return
        self._set(action, "executing", "Applying")
        apply_action(self._settings, proposed, self._audit.id)
        log.info("fix_applied", action_id=action.id, action_type=action.action_type)
        self._set(action, "applied", "Applied, waiting for the new scan")

    @staticmethod
    def _gap(result: CheckResult, finding: FindingRow) -> bool:
        return any(
            c.status != CoverageStatus.ASSESSED for c in result.coverage if c.check_id == finding.check_id
        )

    def confirm(self, attempts: int = 3) -> None:
        """Scan every changed resource again. AWS can take a few seconds to show a change."""
        for attempt in range(attempts):
            last = attempt == attempts - 1
            waiting = self._load(("applied",))
            for action, finding in waiting:
                try:
                    result = self._scan(finding)
                except AwsReadError as exc:
                    if last:
                        self._set(action, "failed", f"Applied, but the new scan failed: {exc}")
                    continue
                still_there = any(f.fingerprint == finding.fingerprint for f in result.findings)
                if not still_there and not self._gap(result, finding):
                    self._set(action, "succeeded", "Fixed and confirmed by a new scan")
                elif last:
                    reason = "the problem is still there" if still_there else "the new scan was incomplete"
                    self._set(action, "failed", f"Applied, but {reason}")
            if not self._load(("applied",)):
                return
            time.sleep(self._retry_seconds)
