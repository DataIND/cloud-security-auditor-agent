"""API, workers, approval and recovery.

Runs on SQLite by default, and on PostgreSQL when TEST_DATABASE_URL is set (as in CI).
"""

import os
import threading
import uuid
from datetime import timedelta
from types import SimpleNamespace

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from app.config import DEV_JWT_SECRET, Settings, get_settings
from app.db import session as db_session
from app.db.models import ActionRow, Audit, AuditEvent, Base, FindingRow, utc_now
from app.db.session import transaction
from app.domain import ActionType, ProposedAction
from app.main import app
from app.security import limits
from app.security.auth import create_token
from app.services import audits
from app.services import remediation as remediation_service
from app.tools.remediation import session_policy
from app.workers import checkpoints, runner
from tests.conftest import ACCOUNT
from tests.fakes import ScriptedModel

BODY = {"account_id": ACCOUNT, "regions": ["us-east-1"]}


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{tmp_path_factory.mktemp('db')}/test.db"
    previous = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = url
    for cached in (
        get_settings,
        db_session.get_engine,
        db_session._session_factory,
        checkpoints.get_checkpointer,
    ):
        cached.cache_clear()
    Base.metadata.create_all(db_session.get_engine())
    checkpoints.setup_checkpoints(get_settings())
    yield
    db_session.get_engine().dispose()
    os.environ.pop("DATABASE_URL")
    if previous:
        os.environ["DATABASE_URL"] = previous
    for cached in (
        get_settings,
        db_session.get_engine,
        db_session._session_factory,
        checkpoints.get_checkpointer,
    ):
        cached.cache_clear()


class FakeRedis:
    def __init__(self):
        self.counts = {}

    def pipeline(self):
        return self

    def incr(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1
        self.last = self.counts[key]

    def expire(self, key, seconds):
        pass

    def execute(self):
        return [self.last, True]

    def ping(self):
        return True


@pytest.fixture
def world(database, lab, monkeypatch):
    """API client plus captured jobs, on a lab account."""
    with transaction() as db:
        for table in reversed(Base.metadata.sorted_tables):
            db.execute(table.delete())
    settings = get_settings()
    jobs: list[tuple[str, str]] = []
    monkeypatch.setattr("app.api.routes.enqueue_audit", lambda i: jobs.append(("audit", i)))
    monkeypatch.setattr("app.api.routes.enqueue_remediation", lambda i: jobs.append(("remediate", i)))
    monkeypatch.setattr("time.sleep", lambda s: None)
    fake_redis = FakeRedis()
    monkeypatch.setattr(limits, "redis_client", lambda: fake_redis)
    monkeypatch.setattr("app.main.redis_client", lambda: fake_redis)

    def headers(user="ann", roles=("auditor",), accounts=("*",)):
        return {"Authorization": f"Bearer {create_token(settings, user, list(roles), list(accounts), 1)}"}

    def start(key=None, user="ann", **body):
        request = headers(user) | {"Idempotency-Key": key or str(uuid.uuid4())}
        return client.post("/audits", json=BODY | body, headers=request)

    def ready(**body):
        """Start an audit and run it up to the approval step."""
        audit_id = start(**body).json()["id"]
        assert runner.run_audit(audit_id, settings) is None
        return audit_id

    def actions(audit_id):
        return client.get(f"/audits/{audit_id}/actions", headers=approver).json()

    def approve(audit_id, chosen, user="bob"):
        body = {"actions": [{"action_id": a["id"], "digest": a["digest"]} for a in chosen]}
        return client.post(f"/audits/{audit_id}/approvals", json=body, headers=headers(user, ["approver"]))

    approver = headers("bob", ["approver"])
    with TestClient(app, raise_server_exceptions=False) as client:
        yield SimpleNamespace(
            client=client,
            settings=settings,
            jobs=jobs,
            headers=headers,
            start=start,
            ready=ready,
            actions=actions,
            approve=approve,
            lab=lab,
        )


def get(world, path, **kwargs):
    return world.client.get(path, headers=world.headers(**kwargs))


def status_of(audit_id):
    with transaction() as db:
        return db.get_one(Audit, audit_id).status


def set_audit(audit_id, **values):
    with transaction() as db:
        db.execute(update(Audit).where(Audit.id == audit_id).values(**values))


def event_kinds(audit_id):
    with transaction() as db:
        query = select(AuditEvent.kind).where(AuditEvent.audit_id == audit_id).order_by(AuditEvent.id)
        return list(db.scalars(query))


# --- The whole lifecycle ---


def test_audit_approve_fix_and_confirm(world):
    audit_id = world.ready()
    assert status_of(audit_id) == "awaiting_approval"
    actions = world.actions(audit_id)
    assert {a["action_type"] for a in actions} == {t.value for t in ActionType}
    assert len(actions) == 8

    response = world.approve(audit_id, actions)
    assert response.json() == {"status": "remediating", "approved": 8}
    assert world.jobs[-1] == ("remediate", audit_id)
    assert runner.run_remediation(audit_id, world.settings) is None

    assert status_of(audit_id) == "completed"
    assert {a["status"] for a in world.actions(audit_id)} == {"succeeded"}
    blocked = world.lab.client("s3").get_public_access_block(Bucket="lab-public-acl")
    assert all(blocked["PublicAccessBlockConfiguration"].values())
    assert checkpoints.get_checkpointer().get_tuple({"configurable": {"thread_id": audit_id}}) is None

    report = get(world, f"/audits/{audit_id}/report").text
    assert "Fixed and confirmed by a new scan" in report
    assert "https://docs.aws.amazon.com/" in report

    second = world.ready()
    data = get(world, f"/audits/{second}").json()
    assert data["resolved_count"] == 8
    findings = get(world, f"/audits/{second}/findings").json()["items"]
    assert {f["status"] for f in findings} == {"recurring"}


def test_only_approved_fixes_run(world):
    audit_id = world.ready()
    chosen = [a for a in world.actions(audit_id) if a["params"].get("bucket") == "lab-public-acl"]
    world.approve(audit_id, chosen)
    runner.run_remediation(audit_id, world.settings)
    statuses = [a["status"] for a in world.actions(audit_id)]
    assert sorted(set(statuses)) == ["rejected", "succeeded"]
    assert statuses.count("succeeded") == 1
    assert not world.lab.client("cloudtrail").get_trail_status(Name="lab-stopped-trail")["IsLogging"]


def test_rejecting_everything_finishes_without_a_job(world):
    audit_id = world.ready()
    assert world.approve(audit_id, []).json() == {"status": "completed", "approved": 0}
    assert ("remediate", audit_id) not in world.jobs


def test_audit_without_fixes_completes_directly(world):
    audit_id = world.ready(domains=["iam"])
    world.client.post(
        f"/audits/{audit_id}/approvals", json={"actions": []}, headers=world.headers("bob", ["approver"])
    )
    world.lab.client("iam").update_access_key(
        UserName="lab-old-key",
        AccessKeyId=world.lab.client("iam").list_access_keys(UserName="lab-old-key")["AccessKeyMetadata"][0][
            "AccessKeyId"
        ],
        Status="Inactive",
    )
    assert status_of(world.ready(domains=["iam"])) == "completed"


# --- Requests ---


def test_same_request_twice_creates_one_audit(world):
    first, second = world.start("same-key-1"), world.start("same-key-1")
    assert (first.status_code, second.status_code) == (202, 200)
    assert first.json()["id"] == second.json()["id"]
    assert len(world.jobs) == 1
    assert world.start("same-key-1", objective="other").status_code == 409
    assert world.start("same-key-1", user="eve").status_code == 202


@pytest.mark.parametrize(
    "change",
    [
        {"account_id": "999999999999"},
        {"account_id": "12"},
        {"regions": []},
        {"regions": ["us-east-1; rm"]},
        {"domains": ["billing"]},
        {"surprise": 1},
    ],
)
def test_invalid_requests(world, change):
    assert world.start(**change).status_code == 422


def test_rate_limit(world, monkeypatch):
    monkeypatch.setattr(world.settings, "audits_per_hour", 1)
    world.start()
    response = world.start()
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0


def test_large_body_is_refused(world):
    assert world.start(objective="x" * 300_000).status_code == 413


def test_findings_pages_and_filters(world):
    audit_id = world.ready()
    seen, after = [], 0
    while after is not None:
        page = get(world, f"/audits/{audit_id}/findings?limit=4&after={after}").json()
        seen += [f["position"] for f in page["items"]]
        after = page["next_after"]
    assert seen == list(range(1, 12))
    critical = get(world, f"/audits/{audit_id}/findings?severity=critical").json()["items"]
    assert {f["check_id"] for f in critical} == {"s3_public_bucket"}


def test_events_stream_and_resume(world):
    audit_id = world.ready()
    world.approve(audit_id, [])
    text = get(world, f"/audits/{audit_id}/events").text
    assert text.startswith("id: ")
    for kind in ("queued", "planned", "specialist_finished", "report_ready", "awaiting_approval", "decided"):
        assert f"event: {kind}\n" in text
    last = text.rstrip().split("\n\n")[-1].split("\n")[0].removeprefix("id: ")
    headers = world.headers() | {"Last-Event-ID": last}
    assert world.client.get(f"/audits/{audit_id}/events", headers=headers).text == ""


def test_report_before_results(world):
    assert get(world, f"/audits/{world.start().json()['id']}/report").status_code == 409


def test_chat(world, monkeypatch):
    audit_id = world.ready()
    answer = {
        "answerable": True,
        "answer": "Turn on Block Public Access for the bucket.",
        "findings": ["F1"],
        "citations": ["G1.1"],
    }
    model = ScriptedModel(ChatDraft=answer, PassageGrades={"relevant": ["G1", "G2"]})
    monkeypatch.setattr("app.api.routes.build_model", lambda settings: model)
    url, body = f"/audits/{audit_id}/chat", {"question": "How do I fix the public S3 bucket?"}
    data = world.client.post(url, json=body, headers=world.headers()).json()
    assert data["answered"] and data["findings"][0]["title"] and data["citations"][0]["url"]
    world.client.post(url, json=body, headers=world.headers())
    assert "Earlier conversation" in model.requests[-1].messages[0].text
    assert get(world, f"/audits/{audit_id}").json()["input_tokens"] == 400


def test_chat_knows_what_was_fixed_and_leaves_room_for_reasoning(world, monkeypatch):
    audit_id = world.ready()
    world.approve(audit_id, world.actions(audit_id))
    runner.run_remediation(audit_id, world.settings)
    answer = {"answerable": True, "answer": "The fix was confirmed.", "findings": ["F1"], "citations": []}
    model = ScriptedModel(ChatDraft=answer, PassageGrades={"relevant": []})
    model.output_headroom = 8192  # As with Claude.
    monkeypatch.setattr("app.api.routes.build_model", lambda settings: model)
    body = {"question": "Is the first bucket still public?"}
    data = world.client.post(f"/audits/{audit_id}/chat", json=body, headers=world.headers()).json()
    assert data["answer"] == "The fix was confirmed."
    prompt = model.requests[-1].messages[0].text
    assert "succeeded. Fixed and confirmed by a new scan" in prompt
    assert "Turn on all four Block Public Access settings" in prompt


def test_health_and_metrics(world):
    assert world.client.get("/health/live").status_code == 200
    assert world.client.get("/health/ready").json() == {"database": True, "redis": True}
    assert "auditor_http_seconds" in world.client.get("/metrics").text


# --- Access ---


@pytest.mark.parametrize(
    ("method", "path", "role", "expected"),
    [
        ("POST", "/audits", "viewer", 403),
        ("POST", "/audits", "approver", 403),
        ("GET", "/audits/{id}/actions", "auditor", 403),
        ("GET", "/audits/{id}/actions", "viewer", 403),
        ("POST", "/audits/{id}/approvals", "auditor", 403),
        ("GET", "/audits/{id}", "approver", 200),
        ("GET", "/audits/{id}", "nobody", 403),
    ],
)
def test_roles(world, method, path, role, expected):
    audit_id = world.start().json()["id"]
    headers = world.headers("x", [role]) | {"Idempotency-Key": "12345678"}
    json = BODY if path == "/audits" else {"actions": []} if method == "POST" else None
    assert (
        world.client.request(method, path.format(id=audit_id), json=json, headers=headers).status_code
        == expected
    )


def test_other_accounts_stay_invisible(world):
    audit_id = world.ready()
    other = world.headers("x", ["viewer", "auditor", "approver"], ["210987654321"])
    for path in ("", "/events", "/findings", "/report", "/actions"):
        assert world.client.get(f"/audits/{audit_id}{path}", headers=other).status_code == 404
    assert world.client.get("/audits", headers=other).json() == []
    assert world.client.get(f"/accounts/{ACCOUNT}/exceptions", headers=other).status_code == 403
    no_accounts = world.headers("x", ["viewer"], [])
    assert world.client.get(f"/audits/{audit_id}", headers=no_accounts).status_code == 404


def _token(key=DEV_JWT_SECRET, algorithm="HS256", **changes):
    settings = get_settings()
    claims = {
        "sub": "x",
        "roles": ["viewer"],
        "accounts": ["*"],
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "exp": utc_now() + timedelta(hours=1),
    } | changes
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm=algorithm)


@pytest.mark.parametrize(
    "token",
    [
        lambda: "garbage",
        lambda: _token(key="x" * 40),
        lambda: _token(key=None, algorithm="none"),
        lambda: _token(exp=utc_now() - timedelta(minutes=1)),
        lambda: _token(exp=None),
        lambda: _token(aud="another-api"),
        lambda: _token(iss="another-issuer"),
    ],
)
def test_bad_tokens(world, token):
    assert world.client.get("/audits", headers={"Authorization": f"Bearer {token()}"}).status_code == 401


def test_missing_token(world):
    assert world.client.get("/audits").status_code == 401


# --- Approval safety ---


def test_two_approvers_at_once_give_one_decision(world):
    audit_id = world.ready()
    actions = world.actions(audit_id)
    selected = {a["id"]: a["digest"] for a in actions}
    gate, outcomes = threading.Barrier(5), []

    def decide(n):
        gate.wait()
        try:
            audits.approve(audit_id, f"user-{n}", selected, "", True)
            outcomes.append("won")
        except audits.ConflictError:
            outcomes.append("lost")

    threads = [threading.Thread(target=decide, args=(n,)) for n in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(outcomes) == ["lost"] * 4 + ["won"]


def test_requester_cannot_approve(world):
    audit_id = world.ready()
    assert world.approve(audit_id, world.actions(audit_id), user="ann").status_code == 403
    assert status_of(audit_id) == "awaiting_approval"


def test_wrong_digest_or_action_changes_nothing(world):
    audit_id = world.ready()
    action = world.actions(audit_id)[0]
    assert world.approve(audit_id, [action | {"digest": "0" * 64}]).status_code == 409
    assert world.approve(audit_id, [action | {"id": str(uuid.uuid4())}]).status_code == 409
    assert status_of(audit_id) == "awaiting_approval"
    assert {a["status"] for a in world.actions(audit_id)} == {"proposed"}


def test_action_changed_in_the_database_is_not_run(world):
    audit_id = world.ready()
    action = next(a for a in world.actions(audit_id) if a["params"].get("bucket") == "lab-public-acl")
    world.approve(audit_id, [action])
    with transaction() as db:
        db.get_one(ActionRow, action["id"]).params = {"bucket": "lab-public-policy"}
    runner.run_remediation(audit_id, world.settings)
    result = next(a for a in world.actions(audit_id) if a["id"] == action["id"])
    assert result["status"] == "failed" and "differs from what was approved" in result["result"]


def _ssh_rule(world, audit_id):
    return next(a for a in world.actions(audit_id) if a["params"].get("allows") == "tcp 22-22")


def test_rule_edited_after_approval_is_not_removed(world):
    audit_id = world.ready()
    action = _ssh_rule(world, audit_id)
    world.approve(audit_id, [action])
    rule = {"IpProtocol": "tcp", "FromPort": 22, "ToPort": 443, "CidrIpv4": "0.0.0.0/0"}
    world.lab.client("ec2").modify_security_group_rules(
        GroupId=action["params"]["group_id"],
        SecurityGroupRules=[{"SecurityGroupRuleId": action["params"]["rule_id"], "SecurityGroupRule": rule}],
    )
    runner.run_remediation(audit_id, world.settings)
    result = next(a for a in world.actions(audit_id) if a["id"] == action["id"])
    assert result["status"] == "failed" and "changed after the approval" in result["result"]


def test_problem_fixed_by_hand_is_skipped(world):
    audit_id = world.ready()
    action = _ssh_rule(world, audit_id)
    world.approve(audit_id, [action])
    world.lab.client("ec2").revoke_security_group_ingress(
        GroupId=action["params"]["group_id"], SecurityGroupRuleIds=[action["params"]["rule_id"]]
    )
    runner.run_remediation(audit_id, world.settings)
    assert next(a for a in world.actions(audit_id) if a["id"] == action["id"])["status"] == "skipped"


def test_unreadable_neighbour_does_not_spoil_a_fix(world, monkeypatch):
    from app.tools import collectors

    audit_id = world.ready(domains=["s3"])
    action = next(a for a in world.actions(audit_id) if a["params"]["bucket"] == "lab-public-acl")
    world.approve(audit_id, [action])
    real = collectors._collect_bucket

    def collect(s3, name):
        if name == "lab-private":
            return collectors.BucketSnapshot(name=name, gaps=[f"{name}: GetBucketAcl: AccessDenied"])
        return real(s3, name)

    monkeypatch.setattr(collectors, "_collect_bucket", collect)
    runner.run_remediation(audit_id, world.settings)
    assert next(a for a in world.actions(audit_id) if a["id"] == action["id"])["status"] == "succeeded"


def test_a_fix_that_does_not_work_is_reported(world, monkeypatch):
    audit_id = world.ready()
    monkeypatch.setattr(remediation_service, "apply_action", lambda *args: None)
    world.approve(audit_id, world.actions(audit_id)[:1])
    runner.run_remediation(audit_id, world.settings)
    result = world.actions(audit_id)[0]
    assert result["status"] == "failed" and "still there" in result["result"]


def test_expired_approval(world):
    audit_id = world.ready()
    set_audit(audit_id, approval_expires_at=utc_now() - timedelta(seconds=1))
    assert world.approve(audit_id, world.actions(audit_id)).status_code == 409
    audits.sweep(world.settings)
    assert status_of(audit_id) == "completed"
    assert {a["status"] for a in world.actions(audit_id)} == {"expired"}


def test_fix_credentials_cover_one_action_on_one_resource():
    action = ProposedAction(
        action_type=ActionType.SG_REVOKE_INGRESS,
        account_id=ACCOUNT,
        region="eu-west-1",
        resource_arn=f"arn:aws:ec2:eu-west-1:{ACCOUNT}:security-group/sg-1",
        params={"group_id": "sg-1", "rule_id": "sgr-1"},
        summary="",
        impact="",
        rollback="",
    )
    assert session_policy(action)["Statement"] == [
        {
            "Effect": "Allow",
            "Action": "ec2:RevokeSecurityGroupIngress",
            "Resource": [
                f"arn:aws:ec2:eu-west-1:{ACCOUNT}:security-group/sg-1",
                f"arn:aws:ec2:eu-west-1:{ACCOUNT}:security-group-rule/sgr-1",
            ],
        }
    ]


# --- Crash recovery ---


class WorkerKilled(BaseException):
    """Not an Exception, so nothing in the application can catch it."""


def test_audit_continues_from_the_last_checkpoint(world):
    audit_id = world.start().json()["id"]

    def die(request):
        raise WorkerKilled

    with pytest.raises(WorkerKilled):
        runner.run_audit(audit_id, world.settings, ScriptedModel(ExplanationDraft=die))
    assert status_of(audit_id) == "running"
    assert runner.run_audit(audit_id, world.settings) is None  # Still leased, so this does nothing.
    assert status_of(audit_id) == "running"

    set_audit(audit_id, lease_until=utc_now() - timedelta(seconds=1))
    assert audits.sweep(world.settings) == ([audit_id], [])
    assert runner.run_audit(audit_id, world.settings, ScriptedModel()) is None
    assert status_of(audit_id) == "awaiting_approval"
    kinds = event_kinds(audit_id)
    assert kinds.count("specialist_started") == 4, "finished steps must not run again"
    assert kinds.count("grounding") == 2


def test_remediation_continues_after_a_crash(world, monkeypatch):
    audit_id = world.ready()
    actions = world.actions(audit_id)
    world.approve(audit_id, actions)
    real, done = remediation_service.apply_action, []

    def die_after_second(settings, action, audit):
        real(settings, action, audit)
        done.append(action.resource_arn)
        if len(done) == 2:
            raise WorkerKilled

    monkeypatch.setattr(remediation_service, "apply_action", die_after_second)
    with pytest.raises(WorkerKilled):
        runner.run_remediation(audit_id, world.settings)
    set_audit(audit_id, lease_until=utc_now() - timedelta(seconds=1))
    assert audits.sweep(world.settings) == ([], [audit_id])
    assert runner.run_remediation(audit_id, world.settings) is None
    statuses = [a["status"] for a in world.actions(audit_id)]
    # The interrupted fix had already worked. It is recorded as our change, and confirmed like the others.
    assert statuses == ["succeeded"] * 8
    assert len(done) == len(set(done)) == 8
    assert status_of(audit_id) == "completed"


def test_worker_that_lost_its_lease_cannot_write(world):
    audit_id = world.start().json()["id"]
    assert audits.claim(audit_id, "slow", "running", world.settings)
    assert not audits.claim(audit_id, "fast", "running", world.settings)
    set_audit(audit_id, lease_until=utc_now() - timedelta(seconds=1))
    assert audits.claim(audit_id, "fast", "running", world.settings)
    assert not audits.renew_lease(audit_id, "slow", world.settings)
    with pytest.raises(audits.LeaseLostError):
        audits.finish(audit_id, "slow", "completed", world.settings)


def test_failed_attempts_are_limited(world, monkeypatch):
    audit_id = world.start().json()["id"]

    def broken(*args):
        raise RuntimeError("bug")

    monkeypatch.setattr(runner, "build_graph", broken)
    delays = []
    for _ in range(world.settings.max_attempts):
        delays.append(runner.run_audit(audit_id, world.settings))
        # A second job for the same audit must not start the next attempt early.
        assert runner.run_audit(audit_id, world.settings) is None
        set_audit(audit_id, not_before=None)
    assert delays == [10, 20, 40, 80, None]
    assert status_of(audit_id) == "failed"
    assert "bug" in get(world, f"/audits/{audit_id}").json()["error"]


def test_lost_job_is_queued_again(world):
    audit_id = world.start().json()["id"]
    assert audits.sweep(world.settings) == ([], [])
    set_audit(audit_id, queued_at=utc_now() - timedelta(hours=1))
    assert audits.sweep(world.settings) == ([audit_id], [])


def test_role_that_cannot_be_assumed_gives_an_honest_report(world, monkeypatch):
    from app.tools.aws import AwsReadError

    def denied(*args):
        raise AwsReadError("AssumeRole", "AccessDenied")

    monkeypatch.setattr(runner, "open_audit_session", denied)
    audit_id = world.ready()
    data = get(world, f"/audits/{audit_id}").json()
    assert data["status"] == "completed"
    assert {c["status"] for c in data["coverage"]} == {"not_assessed"}
    assert "could not be completed" in data["summary"]


# --- Accepted risks ---


def test_accepted_risk_is_listed_without_a_fix(world):
    audit_id = world.ready(domains=["s3"])
    finding = get(world, f"/audits/{audit_id}/findings").json()["items"][0]
    url, headers = f"/accounts/{ACCOUNT}/exceptions", world.headers("bob", ["approver"])
    body = {
        "fingerprint": finding["fingerprint"],
        "reason": "Public download bucket, reviewed",
        "expires_at": (utc_now() + timedelta(days=30)).isoformat(),
    }
    assert world.client.post(url, json=body, headers=world.headers()).status_code == 403
    exception = world.client.post(url, json=body, headers=headers).json()
    too_long = body | {"expires_at": (utc_now() + timedelta(days=900)).isoformat()}
    assert world.client.post(url, json=too_long, headers=headers).status_code == 422

    second = world.ready(domains=["s3"])
    items = get(world, f"/audits/{second}/findings").json()["items"]
    assert sorted(f["status"] for f in items) == ["accepted", "recurring", "recurring"]
    assert len(world.actions(second)) == 2
    assert "Accepted risks" in get(world, f"/audits/{second}/report").text

    assert world.client.delete(f"{url}/{exception['id']}", headers=headers).status_code == 204
    assert get(world, url).json() == []


def test_partial_audit_does_not_reset_history(world):
    world.ready()
    world.ready(domains=["iam"])
    third = world.ready(domains=["s3"])
    items = get(world, f"/audits/{third}/findings").json()["items"]
    assert {f["status"] for f in items} == {"recurring"}


def test_audit_of_another_region_does_not_resolve_anything(world):
    world.ready(domains=["network", "logging"])
    other = world.ready(domains=["network", "logging"], regions=["eu-west-1"])
    assert get(world, f"/audits/{other}").json()["resolved_count"] == 0
    third = world.ready(domains=["network", "logging"])
    items = get(world, f"/audits/{third}/findings").json()["items"]
    assert {f["status"] for f in items} == {"recurring"}


# --- Stored data ---


def test_secrets_are_not_stored(world):
    audit_id = world.start().json()["id"]
    from app.llm.base import ToolCall

    model = ScriptedModel(tools=[ToolCall("1", "get_bucket_tags", {"finding": f"F{n}"}) for n in (1, 2)])
    runner.run_audit(audit_id, world.settings, model)
    with transaction() as db:
        contexts = [r.context for r in db.scalars(select(FindingRow).where(FindingRow.domain == "s3"))]
    assert any(c.get("bucket_tags", {}).get("tags", {}).get("owner") == "web" for c in contexts)
    assert "hunter2" not in str(contexts)


# --- Configuration ---


@pytest.mark.parametrize(
    "values",
    [
        {"jwt_secret": DEV_JWT_SECRET},
        {"jwt_secret": "short"},
        {"aws_endpoint_url": "http://moto"},
        {"llm_provider": "openai", "llm_api_key": "k"},
    ],
)
def test_unsafe_production_settings_are_refused(values):
    safe = {"environment": "production", "jwt_secret": "s" * 40, "llm_provider": "none"}
    Settings(_env_file=None, **safe)
    with pytest.raises(ValueError):
        Settings(_env_file=None, **(safe | values))
