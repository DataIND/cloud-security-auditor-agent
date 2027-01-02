"""Runs the workflow for one audit: takes the lease, resumes from the last checkpoint, and finishes."""

import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from typing import Any

import structlog
from langgraph.types import Command

from app.agents.graph import AuditDeps, build_graph
from app.config import Settings
from app.db.models import Audit
from app.db.session import transaction
from app.llm.base import ChatModel, Usage
from app.llm.client import build_client
from app.llm.providers import build_model
from app.rag.search import get_search
from app.services import audits
from app.services.remediation import ApprovedRemediator
from app.tools.aws import AwsSession, open_audit_session
from app.workers.checkpoints import get_checkpointer

log = structlog.get_logger()


@contextmanager
def _keep_lease(audit_id: str, owner: str, settings: Settings) -> Iterator[None]:
    """Renew the lease in the background, because one LLM call can take minutes."""
    stop = threading.Event()

    def renew() -> None:
        while not stop.wait(settings.worker_lease_seconds / 3):
            try:
                if not audits.renew_lease(audit_id, owner, settings):
                    log.warning("lease_lost")
                    return
            except Exception as exc:
                log.warning("lease_renewal_failed", error=type(exc).__name__)

    thread = threading.Thread(target=renew, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def run_audit(audit_id: str, settings: Settings, model: ChatModel | None = None) -> int | None:
    """Inspect, explain and report. Returns the seconds to wait when the attempt must be repeated."""
    return _run(audit_id, "running", settings, model)


def run_remediation(audit_id: str, settings: Settings) -> int | None:
    """Apply approved fixes. Runs only in the remediation worker."""
    return _run(audit_id, "remediating", settings, None)


def _run(audit_id: str, status: str, settings: Settings, model: ChatModel | None) -> int | None:
    owner = str(uuid.uuid4())
    structlog.contextvars.bind_contextvars(audit_id=audit_id)
    try:
        if not audits.claim(audit_id, owner, status, settings):
            log.info("audit_not_claimed", wanted=status)
            return None
        with transaction() as db:
            audit = db.get_one(Audit, audit_id)
        with _keep_lease(audit_id, owner, settings):
            final = _advance(audit, owner, settings, model)
            audits.finish(audit_id, owner, final, settings)
            if final == "completed":
                # Checkpoints hold account details, and a finished audit does not need them.
                get_checkpointer().delete_thread(audit_id)
        log.info("audit_step_finished", status=final)
        return None
    except audits.LeaseLostError:
        log.warning("stopped_after_losing_lease")
        return None
    except Exception as exc:
        log.exception("audit_attempt_failed")
        return audits.release_after_error(audit_id, owner, f"{type(exc).__name__}: {exc}", settings)
    finally:
        structlog.contextvars.unbind_contextvars("audit_id")


def _advance(audit: Audit, owner: str, settings: Settings, model: ChatModel | None) -> str:
    """Move the workflow forward as far as it goes. Returns the next audit status."""
    session: Callable[[], AwsSession] = cache(
        lambda: open_audit_session(settings, audit.account_id, audit.id)
    )
    store = audits.AuditStore(audit, owner)
    remediating = audit.status == "remediating"
    deps = AuditDeps(
        settings=settings,
        store=store,
        llm=build_client(
            settings,
            None if remediating else model or build_model(settings),
            used=Usage(audit.input_tokens, audit.output_tokens),
            on_use=store.add_usage,
        ),
        search=lambda: get_search(settings),
        session=session,
        remediator=ApprovedRemediator(settings, audit, owner, session) if remediating else None,
    )
    graph = build_graph(deps, get_checkpointer())
    config: Any = {"configurable": {"thread_id": audit.id}}
    snapshot = graph.get_state(config)
    waiting = any(task.interrupts for task in snapshot.tasks)
    if not snapshot.values:
        if remediating:
            raise RuntimeError("The saved workflow is missing")
        start = {
            "audit_id": audit.id,
            "regions": audit.regions,
            "requested_domains": audit.domains,
            "objective": audit.objective,
            "revision": 0,
        }
        graph.invoke(start, config)
    elif waiting and remediating:
        graph.invoke(Command(resume=True), config)
    elif snapshot.next and not waiting:
        graph.invoke(None, config)
    return "awaiting_approval" if graph.get_state(config).next else "completed"
