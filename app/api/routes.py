"""HTTP endpoints."""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse, StreamingResponse
from sqlalchemy import select

from app.agents.chat import answer_question
from app.agents.report import render_report
from app.api.schemas import (
    AccountId,
    ActionOut,
    ApprovalOut,
    ApprovalRequest,
    AuditOut,
    AuditRequest,
    ChatOut,
    ChatRequest,
    ExceptionOut,
    ExceptionRequest,
    FindingOut,
    FindingPage,
)
from app.config import Settings, get_settings
from app.db.models import ActionRow, Audit, AuditEvent, ChatMessage, FindingRow, RiskException, utc_now
from app.db.session import transaction
from app.domain import Severity
from app.llm.base import Usage
from app.llm.client import build_client
from app.llm.providers import build_model
from app.memory.history import active_exceptions, add_exception, finding_exists
from app.rag.search import get_search
from app.security.auth import Principal, Role, require
from app.security.limits import check_rate
from app.services import audits
from app.workers.queue import enqueue_audit, enqueue_remediation

router = APIRouter()

Config = Annotated[Settings, Depends(get_settings)]
Viewer = Annotated[Principal, Depends(require(Role.VIEWER))]
Auditor = Annotated[Principal, Depends(require(Role.AUDITOR))]
Approver = Annotated[Principal, Depends(require(Role.APPROVER))]

FINAL = {"completed", "failed"}
EVENT_POLL_SECONDS = 1.0
KEEP_ALIVE_SECONDS = 15
MAX_STREAM_SECONDS = 3600


def _visible_audit(audit_id: str, principal: Principal) -> Audit:
    with transaction() as db:
        audit = db.get(Audit, audit_id)
    # The same answer for "missing" and "not yours", so audit IDs of other accounts cannot be probed.
    if audit is None or not principal.can_see(audit.account_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Audit not found")
    return audit


def _require_account(account_id: str, principal: Principal) -> None:
    if not principal.can_see(account_id):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You have no access to this account")


# --- Audits ---


@router.post("/audits", status_code=status.HTTP_202_ACCEPTED, tags=["audits"])
def start_audit(
    body: AuditRequest,
    principal: Auditor,
    settings: Config,
    response: Response,
    idempotency_key: Annotated[str, Header(min_length=8, max_length=200)],
) -> AuditOut:
    """Start an audit. Sending the same request again returns the first audit."""
    _require_account(body.account_id, principal)
    if body.account_id not in settings.allowed_account_ids:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "This account is not in ALLOWED_ACCOUNT_IDS"
        )
    check_rate("audits", principal.subject, settings.audits_per_hour, 3600)
    domains = [domain.value for domain in body.domains]
    audit, created = audits.create_audit(
        principal.subject, idempotency_key, body.account_id, body.regions, domains, body.objective
    )
    if created:
        enqueue_audit(audit.id)
    else:
        response.status_code = status.HTTP_200_OK
        response.headers["Idempotent-Replay"] = "true"
    response.headers["Location"] = f"/audits/{audit.id}"
    return AuditOut.model_validate(audit)


@router.get("/audits", tags=["audits"])
def list_audits(
    principal: Viewer,
    account_id: AccountId | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=10_000)] = 0,
) -> list[AuditOut]:
    query = select(Audit).order_by(Audit.created_at.desc(), Audit.id).limit(limit).offset(offset)
    if account_id:
        query = query.where(Audit.account_id == account_id)
    if "*" not in principal.accounts:
        query = query.where(Audit.account_id.in_(principal.accounts))
    with transaction() as db:
        return [AuditOut.model_validate(audit) for audit in db.scalars(query)]


@router.get("/audits/{audit_id}", tags=["audits"])
def get_audit(audit_id: str, principal: Viewer) -> AuditOut:
    return AuditOut.model_validate(_visible_audit(audit_id, principal))


@router.get("/audits/{audit_id}/events", tags=["audits"])
async def stream_events(
    audit_id: str,
    request: Request,
    principal: Viewer,
    last_event_id: Annotated[str | None, Header()] = None,
) -> StreamingResponse:
    """Live progress as server-sent events. Send ``Last-Event-ID`` to continue after a lost connection."""
    await run_in_threadpool(_visible_audit, audit_id, principal)
    start = int(last_event_id) if last_event_id and last_event_id.isdigit() else 0
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(
        _events(audit_id, request, start), media_type="text/event-stream", headers=headers
    )


def _read_events(audit_id: str, after: int) -> tuple[str, list[AuditEvent]]:
    with transaction() as db:
        # Read the status first: an event written later is then never missed when the audit ends.
        current = db.scalar(select(Audit.status).where(Audit.id == audit_id)) or "failed"
        query = select(AuditEvent).where(AuditEvent.audit_id == audit_id, AuditEvent.id > after)
        return current, list(db.scalars(query.order_by(AuditEvent.id).limit(200)))


async def _events(audit_id: str, request: Request, after: int) -> AsyncIterator[str]:
    started = last_sent = time.monotonic()
    while time.monotonic() - started < MAX_STREAM_SECONDS and not await request.is_disconnected():
        current, events = await run_in_threadpool(_read_events, audit_id, after)
        for event in events:
            after = event.id
            body = {"message": event.message, "data": event.data, "at": event.created_at.isoformat()}
            yield f"id: {event.id}\nevent: {event.kind}\ndata: {json.dumps(body)}\n\n"
        if events:
            last_sent = time.monotonic()
            continue
        if current in FINAL:
            return
        if time.monotonic() - last_sent > KEEP_ALIVE_SECONDS:
            last_sent = time.monotonic()
            yield ": keep-alive\n\n"
        await asyncio.sleep(EVENT_POLL_SECONDS)


# --- Results ---


@router.get("/audits/{audit_id}/findings", tags=["results"])
def get_findings(
    audit_id: str,
    principal: Viewer,
    severity: Severity | None = None,
    check_id: Annotated[str | None, Query(max_length=50)] = None,
    after: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> FindingPage:
    """Findings from the highest risk to the lowest."""
    _visible_audit(audit_id, principal)
    query = select(FindingRow).where(FindingRow.audit_id == audit_id, FindingRow.position > after)
    if severity:
        query = query.where(FindingRow.severity == severity.value)
    if check_id:
        query = query.where(FindingRow.check_id == check_id)
    with transaction() as db:
        rows = list(db.scalars(query.order_by(FindingRow.position).limit(limit + 1)))
    items = [FindingOut.model_validate(row) for row in rows[:limit]]
    return FindingPage(items=items, next_after=items[-1].position if len(rows) > limit else None)


def _with_results(audit_id: str, principal: Principal) -> Audit:
    audit = _visible_audit(audit_id, principal)
    if audit.results_at is None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"No results yet: the audit is {audit.status}")
    return audit


@router.get("/audits/{audit_id}/report", tags=["results"], response_class=PlainTextResponse)
def get_report(audit_id: str, principal: Viewer) -> Response:
    """The report as Markdown, always with the current state of each fix."""
    audit = _with_results(audit_id, principal)
    with transaction() as db:
        query = select(FindingRow).where(FindingRow.audit_id == audit_id).order_by(FindingRow.position)
        findings = [FindingOut.model_validate(row).model_dump() for row in db.scalars(query)]
        rows = db.scalars(select(ActionRow).where(ActionRow.audit_id == audit_id))
        actions = [ActionOut.model_validate(row).model_dump() for row in rows]
    text = render_report(AuditOut.model_validate(audit).model_dump(mode="json"), findings, actions)
    return Response(text, media_type="text/markdown; charset=utf-8")


@router.post("/audits/{audit_id}/chat", tags=["results"])
def chat(audit_id: str, body: ChatRequest, principal: Viewer, settings: Config) -> ChatOut:
    """Ask about the results. Answers come only from this audit and the guidance, and name their sources."""
    audit = _with_results(audit_id, principal)
    check_rate("chat", principal.subject, settings.chat_requests_per_minute, 60)
    with transaction() as db:
        rows = list(
            db.scalars(
                select(FindingRow).where(FindingRow.audit_id == audit_id).order_by(FindingRow.position)
            )
        )
        actions = {
            action.finding_id: action
            for action in db.scalars(select(ActionRow).where(ActionRow.audit_id == audit_id))
        }
        past = db.scalars(
            select(ChatMessage)
            .where(ChatMessage.audit_id == audit_id, ChatMessage.user_id == principal.subject)
            .order_by(ChatMessage.id.desc())
            .limit(3)
        ).all()
    open_rows = [row for row in rows if row.status != "accepted"]

    def add_usage(usage: Usage, cost: float) -> None:
        audits.AuditStore(audit, "").add_usage(usage, cost)

    model = build_model(settings)
    # One question takes up to three calls. Room for reasoning comes on top of the configured limit.
    limit = settings.chat_max_tokens_per_request + 3 * (model.output_headroom if model else 0)
    llm = build_client(settings, model, on_use=add_usage, max_tokens=limit)
    result = answer_question(
        llm,
        get_search(settings),
        body.question,
        audit.summary or "",
        [audits.to_finding(row, actions.get(row.id)) for row in open_rows],
        {
            row.fingerprint: f"{actions[row.id].status}. {actions[row.id].result or ''}".strip()
            for row in open_rows
            if row.id in actions
        },
        [(message.question, message.answer) for message in reversed(past) if message.answered],
        settings.rag_top_k,
        settings.rag_llm_grading,
    )
    message = ChatMessage(
        audit_id=audit_id,
        user_id=principal.subject,
        question=body.question,
        answer=result.answer,
        answered=result.answered,
    )
    with transaction() as db:
        db.add(message)
    by_key = {row.fingerprint: row for row in open_rows}
    return ChatOut(
        answer=result.answer,
        answered=result.answered,
        findings=[
            {"id": by_key[key].id, "title": by_key[key].title, "resource_id": by_key[key].resource_id}
            for key in result.finding_keys
        ],
        citations=[citation.model_dump() for citation in result.citations],
    )


# --- Approval ---


@router.get("/audits/{audit_id}/actions", tags=["approval"])
def get_actions(audit_id: str, principal: Approver) -> list[ActionOut]:
    """Proposed fixes with their exact parameters, effect, and rollback."""
    _visible_audit(audit_id, principal)
    query = (
        select(ActionRow)
        .join(FindingRow, FindingRow.id == ActionRow.finding_id)
        .where(ActionRow.audit_id == audit_id)
        .order_by(FindingRow.position)
    )
    with transaction() as db:
        return [ActionOut.model_validate(row) for row in db.scalars(query)]


@router.post("/audits/{audit_id}/approvals", status_code=status.HTTP_202_ACCEPTED, tags=["approval"])
def approve(audit_id: str, body: ApprovalRequest, principal: Approver, settings: Config) -> ApprovalOut:
    """Decide once for the whole audit: the listed fixes run and all others are rejected."""
    _visible_audit(audit_id, principal)
    selected = {item.action_id: item.digest for item in body.actions}
    if len(selected) != len(body.actions):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "An action is listed twice")
    try:
        new_status, count = audits.approve(
            audit_id, principal.subject, selected, body.comment, settings.require_four_eyes
        )
    except PermissionError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
    if count:
        enqueue_remediation(audit_id)
    return ApprovalOut(status=new_status, approved=count)


# --- Accepted risks ---


@router.get("/accounts/{account_id}/exceptions", tags=["accepted risks"])
def list_exceptions(account_id: AccountId, principal: Viewer) -> list[ExceptionOut]:
    _require_account(account_id, principal)
    with transaction() as db:
        return [ExceptionOut.model_validate(e) for e in active_exceptions(db, account_id)]


@router.post(
    "/accounts/{account_id}/exceptions", status_code=status.HTTP_201_CREATED, tags=["accepted risks"]
)
def accept_risk(account_id: AccountId, body: ExceptionRequest, principal: Approver) -> ExceptionOut:
    """Accept a known finding until a date. Later audits still list it, but propose no fix."""
    _require_account(account_id, principal)
    with transaction() as db:
        if not finding_exists(db, account_id, body.fingerprint):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No finding with this fingerprint in this account")
        exception = add_exception(
            db, account_id, body.fingerprint, body.reason, principal.subject, body.expires_at
        )
        db.flush()
        return ExceptionOut.model_validate(exception)


@router.delete(
    "/accounts/{account_id}/exceptions/{exception_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["accepted risks"],
)
def revoke_exception(account_id: AccountId, exception_id: str, principal: Approver) -> None:
    _require_account(account_id, principal)
    with transaction() as db:
        exception = db.get(RiskException, exception_id)
        if exception is None or exception.account_id != account_id or exception.revoked_at:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Exception not found")
        exception.revoked_at = utc_now()
