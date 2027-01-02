"""Celery application and the functions that add jobs to it. Imports nothing heavy, so the API can use it."""

import structlog
from celery import Celery
from kombu.exceptions import OperationalError

from app.config import get_settings

log = structlog.get_logger()

AUDIT_QUEUE = "audit"
REMEDIATION_QUEUE = "remediation"

celery_app = Celery("auditor", broker=get_settings().redis_url, include=["app.workers.tasks"])
celery_app.conf.update(
    task_ignore_result=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    # Longer than any audit. Lost jobs are found by the sweep, not by redelivery.
    broker_transport_options={"visibility_timeout": 6 * 3600},
    broker_connection_retry_on_startup=True,
    task_publish_retry_policy={"max_retries": 2, "interval_start": 0.1, "interval_max": 0.5},
    worker_hijack_root_logger=False,
    task_default_queue=AUDIT_QUEUE,
    task_routes={"remediate": {"queue": REMEDIATION_QUEUE}},
    beat_schedule={"sweep": {"task": "sweep", "schedule": 60.0, "options": {"expires": 50}}},
)


def _send(task: str, audit_id: str) -> None:
    """The database is the source of truth. If Redis is down, the sweep queues the job later."""
    try:
        celery_app.send_task(task, args=[audit_id])
    except (OperationalError, OSError) as exc:
        log.warning("enqueue_failed", task=task, audit_id=audit_id, error=type(exc).__name__)


def enqueue_audit(audit_id: str) -> None:
    _send("audit", audit_id)


def enqueue_remediation(audit_id: str) -> None:
    _send("remediate", audit_id)
