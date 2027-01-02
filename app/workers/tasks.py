"""Celery tasks. The work itself is in ``runner``, which does not depend on Celery."""

from typing import Any

from celery.signals import worker_process_init, worker_ready

from app.config import get_settings
from app.observability import configure_logging, serve_worker_metrics
from app.services.audits import sweep
from app.workers.queue import celery_app, enqueue_audit, enqueue_remediation
from app.workers.runner import run_audit, run_remediation


@worker_process_init.connect
def _start(**_: Any) -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)


@worker_ready.connect
def _ready(**_: Any) -> None:
    serve_worker_metrics()


@celery_app.task(name="audit", bind=True, max_retries=None)
def audit_task(self: Any, audit_id: str) -> None:
    if delay := run_audit(audit_id, get_settings()):
        raise self.retry(countdown=delay + 1)


@celery_app.task(name="remediate", bind=True, max_retries=None)
def remediate_task(self: Any, audit_id: str) -> None:
    if delay := run_remediation(audit_id, get_settings()):
        raise self.retry(countdown=delay + 1)


@celery_app.task(name="sweep")
def sweep_task() -> None:
    audits, remediations = sweep(get_settings())
    for audit_id in audits:
        enqueue_audit(audit_id)
    for audit_id in remediations:
        enqueue_remediation(audit_id)
