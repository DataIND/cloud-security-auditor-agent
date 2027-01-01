"""The audit engine: detection, decoys, and honest reporting of gaps."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError

from app.checks import rules
from app.checks.runner import run_domain
from app.config import Settings
from app.domain import CoverageStatus, Domain, Severity
from app.tools import collectors
from app.tools.aws import AccountNotAllowedError, WrongAccountError, open_audit_session
from app.tools.collectors import (
    AccessKeySnapshot,
    BucketSnapshot,
    IamSnapshot,
    IngressRule,
    LoggingSnapshot,
    NetworkSnapshot,
    S3Snapshot,
    SecurityGroupSnapshot,
    TrailSnapshot,
    is_full_admin,
)
from evals.lab import GROUND_TRUTH, resource_name
from tests.conftest import ACCOUNT

OPEN = dict.fromkeys(collectors.BPA_KEYS, False)
BLOCKED = dict.fromkeys(collectors.BPA_KEYS, True)


def test_lab_finds_every_planted_problem_and_no_decoy(lab, settings):
    found = {
        (finding.check_id, resource_name(finding))
        for domain in Domain
        for finding in run_domain(lab, domain, ["us-east-1"], settings).findings
    }
    assert found == {(item["check_id"], item["resource"]) for item in GROUND_TRUTH["vulnerable"]}


def test_same_account_state_gives_the_same_fingerprints(lab, settings):
    runs = [
        sorted(f.fingerprint for d in Domain for f in run_domain(lab, d, ["us-east-1"], settings).findings)
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    assert len(set(runs[0])) == len(runs[0])


# --- S3 ---


def bucket(**kwargs) -> BucketSnapshot:
    defaults = {"name": "b", "block_public_access": OPEN, "policy_is_public": False, "public_acl_grants": []}
    return BucketSnapshot(**(defaults | kwargs))


@pytest.mark.parametrize(
    ("snapshot", "account_bpa", "is_public"),
    [
        (bucket(policy_is_public=True), OPEN, True),
        (bucket(policy_is_public=True), BLOCKED, False),
        (bucket(policy_is_public=True, block_public_access=BLOCKED), OPEN, False),
        (bucket(policy_is_public=True, block_public_access=OPEN | {"BlockPublicPolicy": True}), OPEN, True),
        (bucket(public_acl_grants=["AllUsers:READ"]), OPEN, True),
        (bucket(public_acl_grants=["AllUsers:READ"], acls_disabled=True), OPEN, False),
        (bucket(public_acl_grants=["AllUsers:READ"]), OPEN | {"IgnorePublicAcls": True}, False),
        (bucket(acls_disabled=True), OPEN, False),
    ],
)
def test_public_bucket_respects_every_block_setting(snapshot, account_bpa, is_public):
    s3 = S3Snapshot(account_block_public_access=account_bpa, buckets=[snapshot])
    checks = {f.check_id for f in rules.check_public_buckets(s3, ACCOUNT).findings}
    assert ("s3_public_bucket" in checks) is is_public


@pytest.mark.parametrize(
    ("snapshot", "account_bpa", "flagged"),
    [
        (bucket(), OPEN, True),
        (bucket(acls_disabled=True), OPEN, False),
        (bucket(), OPEN | {"IgnorePublicAcls": True}, False),
        (bucket(block_public_access=BLOCKED), OPEN, False),
        (bucket(), None, False),
        (bucket(gaps=["b: GetBucketOwnershipControls: AccessDenied"]), OPEN, False),
    ],
)
def test_bucket_that_lets_objects_become_public(snapshot, account_bpa, flagged):
    s3 = S3Snapshot(account_block_public_access=account_bpa, buckets=[snapshot])
    checks = {f.check_id for f in rules.check_public_buckets(s3, ACCOUNT).findings}
    assert checks == ({"s3_object_acls_allowed"} if flagged else set())


def test_unreadable_bucket_is_a_gap_not_a_pass():
    s3 = S3Snapshot(
        account_block_public_access=OPEN,
        buckets=[
            bucket(name="locked", policy_is_public=None, gaps=["locked: GetBucketPolicyStatus: AccessDenied"])
        ],
    )
    coverage = rules.check_public_buckets(s3, ACCOUNT).coverage[0]
    assert coverage.status == CoverageStatus.NOT_ASSESSED
    assert "AccessDenied" in coverage.reasons[0]


# --- Network ---


def network(**rule) -> NetworkSnapshot:
    defaults = {
        "rule_id": "sgr-1",
        "group_id": "sg-1",
        "protocol": "tcp",
        "from_port": 22,
        "to_port": 22,
        "cidr": "0.0.0.0/0",
    }
    return NetworkSnapshot(
        region="us-east-1",
        groups={"sg-1": SecurityGroupSnapshot(group_id="sg-1", name="web", attached_interfaces=1)},
        ingress_rules=[IngressRule(**(defaults | rule))],
    )


@pytest.mark.parametrize(
    ("rule", "exposed"),
    [
        ({}, [22]),
        ({"cidr": "::/0"}, [22]),
        ({"from_port": 20, "to_port": 4000}, [22, 3389]),
        ({"protocol": "-1", "from_port": -1, "to_port": -1}, [22, 3389]),
        ({"protocol": "udp", "from_port": 3389, "to_port": 3389}, [3389]),
        ({"protocol": "udp"}, None),
        ({"protocol": "icmp", "from_port": -1, "to_port": -1}, None),
        ({"from_port": 443, "to_port": 443}, None),
        ({"cidr": "10.0.0.0/8"}, None),
        ({"cidr": "0.0.0.0/1"}, [22]),
        ({"cidr": "128.0.0.0/1"}, [22]),
        ({"cidr": "2000::/3"}, [22]),
        ({"cidr": "203.0.113.0/24"}, None),
        ({"cidr": "fd00::/8"}, None),
    ],
)
def test_admin_ports(rule, exposed):
    findings = rules.check_admin_ports(network(**rule), ACCOUNT, [22, 3389]).findings
    assert [f.evidence["admin_ports_exposed"] for f in findings] == ([exposed] if exposed else [])


def test_prefix_list_that_contains_everything(session, settings):
    ec2 = session.client("ec2")
    lists = {}
    for name, cidr in (("everyone", "0.0.0.0/0"), ("office", "203.0.113.0/24")):
        lists[name] = ec2.create_managed_prefix_list(
            PrefixListName=name, MaxEntries=5, AddressFamily="IPv4", Entries=[{"Cidr": cidr}]
        )["PrefixList"]["PrefixListId"]

    rows = [
        {
            "SecurityGroupRuleId": f"sgr-{name}",
            "GroupId": "sg-1",
            "IsEgress": False,
            "IpProtocol": "tcp",
            "FromPort": 22,
            "ToPort": 22,
            "PrefixListId": list_id,
        }
        for name, list_id in (lists | {"denied": "pl-00000000"}).items()
    ]

    class Rules:
        """The mock has no security group rules with a prefix list, so they are added here."""

        def __getattr__(self, name):
            return getattr(ec2, name)

        def get_paginator(self, name):
            if name == "describe_security_group_rules":
                return SimpleNamespace(paginate=lambda **kwargs: [{"SecurityGroupRules": rows}])
            real = ec2.get_paginator(name)

            def paginate(**kwargs):
                if kwargs.get("PrefixListId") == "pl-00000000":
                    raise ClientError({"Error": {"Code": "AccessDenied"}}, name)
                yield from real.paginate(**kwargs)

            return SimpleNamespace(paginate=paginate)

    session.client = lambda *args: Rules()
    result = run_domain(session, Domain.NETWORK, ["us-east-1"], settings)
    assert [f.evidence["rule_id"] for f in result.findings] == ["sgr-everyone"]
    assert "contains 0.0.0.0/0" in result.findings[0].evidence["source"]
    assert "pl-00000000" in result.coverage[0].reasons[0], "an unreadable list is a gap"


def test_wide_rule_warns_that_other_ports_close_too():
    action = rules.check_admin_ports(network(from_port=0, to_port=65535), ACCOUNT, [22]).findings[0].action
    assert action and "every other port" in action.impact


def test_unattached_group_ranks_lower():
    snapshot = network()
    snapshot.groups["sg-1"].attached_interfaces = 0
    assert rules.check_admin_ports(snapshot, ACCOUNT, [22]).findings[0].severity == Severity.MEDIUM


# --- IAM ---


@pytest.mark.parametrize(
    ("age", "active", "flagged"), [(91, True, True), (90, True, False), (400, False, False)]
)
def test_key_age_limit(age, active, flagged):
    now = datetime(2026, 6, 1, tzinfo=UTC)
    key = AccessKeySnapshot(
        user_name="u",
        user_arn=f"arn:aws:iam::{ACCOUNT}:user/u",
        key_id="AKIAIOSFODNN7EXAMPLE",
        active=active,
        created_at=now - timedelta(days=age),
    )
    findings = rules.check_old_keys(IamSnapshot(access_keys=[key]), ACCOUNT, 90, now).findings
    assert bool(findings) is flagged


def test_unknown_last_use_is_not_reported_as_unused():
    now = datetime(2026, 6, 1, tzinfo=UTC)
    key = AccessKeySnapshot(
        user_name="u",
        user_arn="arn",
        key_id="AKIAIOSFODNN7EXAMPLE",
        active=True,
        created_at=now - timedelta(days=200),
        last_use_known=False,
    )
    finding = rules.check_old_keys(IamSnapshot(access_keys=[key]), ACCOUNT, 90, now).findings[0]
    assert finding.evidence["days_since_last_use"] == "could not be read"
    assert finding.action and "could not be read" in finding.action.impact


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ({"Effect": "Allow", "Action": "*", "Resource": "*"}, True),
        ({"Effect": "Allow", "Action": ["s3:*", "*:*"], "Resource": ["*"]}, True),
        ({"Effect": "Deny", "Action": "*", "Resource": "*"}, False),
        ({"Effect": "Allow", "Action": "s3:*", "Resource": "*"}, False),
        ({"Effect": "Allow", "Action": "*", "Resource": "arn:aws:s3:::x"}, False),
        ({"Effect": "Allow", "NotAction": "iam:*", "Resource": "*"}, False),
        ({"Effect": "Allow", "NotAction": ["iam:*", "organizations:*"], "Resource": "*"}, False),
        ({"Effect": "Allow", "NotAction": "aws-portal:*", "Resource": "*"}, True),
        ({"Effect": "Deny", "NotAction": "aws-portal:*", "Resource": "*"}, False),
        ({"Effect": "Allow", "Action": "*", "Resource": "*", "Condition": {"Bool": {"x": "y"}}}, False),
    ],
)
def test_full_admin_detection(statement, expected):
    assert is_full_admin({"Statement": statement}) is expected


# --- Logging ---


def trail(**kwargs) -> TrailSnapshot:
    defaults = {
        "name": "t",
        "arn": f"arn:aws:cloudtrail:us-east-1:{ACCOUNT}:trail/t",
        "home_region": "us-east-1",
        "multi_region": True,
        "is_logging": True,
        "records_management_events": True,
    }
    return TrailSnapshot(**(defaults | kwargs))


@pytest.mark.parametrize(
    ("trails", "resources"),
    [
        ([trail()], []),
        ([trail(), trail(name="old", is_logging=False)], []),
        ([trail(is_logging=False)], ["t"]),
        ([trail(delivery_error="AccessDenied")], ["t"]),
        ([trail(), trail(name="old", delivery_error="NoSuchBucket")], []),
        ([trail(multi_region=False)], ["account"]),
        ([trail(records_management_events=False)], ["account"]),
        ([], ["account"]),
    ],
)
def test_cloudtrail(trails, resources):
    findings = rules.check_cloudtrail(LoggingSnapshot(trails=trails), ACCOUNT).findings
    assert [f.resource_id for f in findings] == resources


def test_unknown_trail_status_is_never_reported_as_missing_logging():
    snapshot = LoggingSnapshot(trails=[trail(is_logging=None)], gaps=["t: GetTrailStatus: AccessDenied"])
    result = rules.check_cloudtrail(snapshot, ACCOUNT)
    assert result.findings == []
    assert result.coverage[0].status == CoverageStatus.NOT_ASSESSED


# --- Access ---


class DeniedClient:
    """Answers every call with AccessDenied."""

    def __getattr__(self, name):
        def denied(*args, **kwargs):
            raise ClientError({"Error": {"Code": "AccessDenied"}}, name)

        return denied

    def get_paginator(self, name):
        class Paginator:
            def paginate(self, **kwargs):
                def pages():
                    raise ClientError({"Error": {"Code": "AccessDenied"}}, name)
                    yield

                return pages()

        return Paginator()


def test_no_permissions_means_not_assessed_everywhere(session, settings, monkeypatch):
    monkeypatch.setattr(session, "client", lambda *args: DeniedClient())
    for domain in Domain:
        result = run_domain(session, domain, ["us-east-1"], settings)
        assert result.findings == []
        assert {c.status for c in result.coverage} == {CoverageStatus.NOT_ASSESSED}


def test_account_outside_the_allow_list_is_refused(aws, settings):
    with pytest.raises(AccountNotAllowedError):
        open_audit_session(settings, "999999999999", "x")


def test_credentials_for_another_account_are_refused(aws):
    settings = Settings(
        _env_file=None,
        allowed_account_ids=[ACCOUNT],
        audit_role_arn_template="arn:aws:iam::210987654321:role/Wrong",
    )
    with pytest.raises(WrongAccountError):
        open_audit_session(settings, ACCOUNT, "x")
