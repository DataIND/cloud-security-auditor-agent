"""Deterministic checks.

Every check is a pure function from a snapshot to findings. It makes no AWS call and uses no LLM, so the
same account state always gives the same result.
"""

from datetime import UTC, datetime
from ipaddress import ip_network

from app.checks.catalog import CHECKS
from app.domain import (
    ActionType,
    CheckResult,
    Coverage,
    CoverageStatus,
    Finding,
    ProposedAction,
    Severity,
    coverage_for,
)
from app.tools.collectors import (
    BPA_KEYS,
    BucketSnapshot,
    IamSnapshot,
    IngressRule,
    LoggingSnapshot,
    NetworkSnapshot,
    S3Snapshot,
    TrailSnapshot,
)

BASE_RISK = {Severity.CRITICAL: 90, Severity.HIGH: 70, Severity.MEDIUM: 45, Severity.LOW: 20}
GLOBAL = "global"


def _finding(
    check_id: str,
    *,
    severity: Severity,
    account_id: str,
    region: str,
    resource_id: str,
    resource_arn: str,
    evidence: dict,
    risk_bonus: int = 0,
    cis: str | None = None,
    manual_steps: list[str] | None = None,
    action: ProposedAction | None = None,
) -> Finding:
    spec = CHECKS[check_id]
    return Finding(
        check_id=check_id,
        title=spec.title,
        domain=spec.domain,
        severity=severity,
        risk_score=min(100, BASE_RISK[severity] + risk_bonus),
        cis=cis or spec.cis,
        account_id=account_id,
        region=region,
        resource_id=resource_id,
        resource_arn=resource_arn,
        evidence=evidence,
        manual_steps=manual_steps or [],
        action=action,
    )


# --- S3 -----------------------------------------------------------------------------------------------


def check_public_buckets(snapshot: S3Snapshot, account_id: str) -> CheckResult:
    result = CheckResult()
    gaps = list(snapshot.gaps)
    evaluated = 0
    for bucket in snapshot.buckets:
        reasons = _public_reasons(bucket, snapshot.account_block_public_access)
        if reasons:
            evaluated += 1
            result.findings.append(_public_bucket_finding(bucket, snapshot, account_id, reasons))
        elif _exposure_was_readable(bucket):
            evaluated += 1
            if _objects_can_be_public(bucket, snapshot.account_block_public_access):
                result.findings.append(_object_acls_finding(bucket, account_id))
        gaps.extend(bucket.gaps)
    for check_id in ("s3_public_bucket", "s3_object_acls_allowed"):
        result.coverage.append(coverage_for(check_id, GLOBAL, evaluated, gaps))
    return result


def _exposure_was_readable(bucket: BucketSnapshot) -> bool:
    acl_known = bucket.acls_disabled or bucket.public_acl_grants is not None
    return bucket.policy_is_public is not None and acl_known


def _public_reasons(bucket: BucketSnapshot, account_bpa: dict[str, bool] | None) -> list[str]:
    """Why the bucket is reachable after Block Public Access on both levels is applied."""

    def blocked(key: str) -> bool:
        return bool((account_bpa or {}).get(key) or (bucket.block_public_access or {}).get(key))

    reasons = []
    if bucket.policy_is_public and not blocked("RestrictPublicBuckets"):
        reasons.append("bucket policy allows public access")
    if bucket.public_acl_grants and not bucket.acls_disabled and not blocked("IgnorePublicAcls"):
        reasons.append("bucket ACL grants " + ", ".join(bucket.public_acl_grants))
    return reasons


def _objects_can_be_public(bucket: BucketSnapshot, account_bpa: dict[str, bool] | None) -> bool:
    """True only when every setting that could prevent it is known to be off."""
    if bucket.gaps or bucket.acls_disabled or account_bpa is None or bucket.block_public_access is None:
        return False
    return not (account_bpa.get("IgnorePublicAcls") or bucket.block_public_access.get("IgnorePublicAcls"))


def _object_acls_finding(bucket: BucketSnapshot, account_id: str) -> Finding:
    return _finding(
        "s3_object_acls_allowed",
        severity=Severity.MEDIUM,
        account_id=account_id,
        region=bucket.region,
        resource_id=bucket.name,
        resource_arn=f"arn:aws:s3:::{bucket.name}",
        evidence={"acls_disabled": False, "bucket_block_public_access": bucket.block_public_access},
        action=_block_public_access(
            bucket,
            account_id,
            "Objects that were made public one by one stop being reachable. The objects are not listed here, "
            "so check whether a website or download link uses them.",
        ),
    )


def _block_public_access(bucket: BucketSnapshot, account_id: str, impact: str) -> ProposedAction:
    previous = {key: str((bucket.block_public_access or {}).get(key, False)).lower() for key in BPA_KEYS}
    return ProposedAction(
        action_type=ActionType.S3_BLOCK_PUBLIC_ACCESS,
        account_id=account_id,
        region=bucket.region,
        resource_arn=f"arn:aws:s3:::{bucket.name}",
        params={"bucket": bucket.name},
        summary=f"Turn on all four Block Public Access settings for bucket {bucket.name}",
        impact=impact,
        rollback=f"Restore the previous Block Public Access settings: {previous}",
    )


def _public_bucket_finding(
    bucket: BucketSnapshot, snapshot: S3Snapshot, account_id: str, reasons: list[str]
) -> Finding:
    writable = any(g.endswith((":WRITE", ":FULL_CONTROL")) for g in bucket.public_acl_grants or [])
    return _finding(
        "s3_public_bucket",
        severity=Severity.CRITICAL,
        risk_bonus=8 if writable else 0,
        account_id=account_id,
        region=bucket.region,
        resource_id=bucket.name,
        resource_arn=f"arn:aws:s3:::{bucket.name}",
        evidence={
            "public_because": reasons,
            "bucket_block_public_access": bucket.block_public_access or "unknown",
            "account_block_public_access": snapshot.account_block_public_access or "unknown",
        },
        action=_block_public_access(
            bucket,
            account_id,
            "Anonymous and public access stops immediately. A website or download link that serves files "
            "straight from this bucket will stop working.",
        ),
    )


# --- Network ------------------------------------------------------------------------------------------


def check_admin_ports(snapshot: NetworkSnapshot, account_id: str, admin_ports: list[int]) -> CheckResult:
    result = CheckResult()
    for rule in snapshot.ingress_rules:
        exposed = _exposed_ports(rule, admin_ports)
        if exposed and is_internet_wide(rule.cidr):
            result.findings.append(_admin_port_finding(rule, snapshot, account_id, exposed))
    evaluated = 0 if snapshot.gaps else len(snapshot.groups)
    result.coverage.append(coverage_for("sg_admin_port_open", snapshot.region, evaluated, snapshot.gaps))
    return result


def is_internet_wide(cidr: str) -> bool:
    """True for "everywhere" and for public ranges so large that they amount to it.

    Without this, 0.0.0.0/1 plus 128.0.0.0/1 would open a port to everyone and still look clean.
    """
    network = ip_network(cidr, strict=False)
    widest = 8 if network.version == 4 else 16
    return network.prefixlen <= widest and not network.is_private


def _exposed_ports(rule: IngressRule, admin_ports: list[int]) -> list[int]:
    if rule.protocol == "-1":
        return admin_ports
    if rule.protocol not in {"tcp", "6", "udp", "17"}:
        return []
    ports = [port for port in admin_ports if rule.from_port <= port <= rule.to_port]
    # RDP also runs over UDP. SSH does not.
    return [port for port in ports if port == 3389] if rule.protocol in {"udp", "17"} else ports


def _admin_port_finding(
    rule: IngressRule, snapshot: NetworkSnapshot, account_id: str, exposed: list[int]
) -> Finding:
    group = snapshot.groups.get(rule.group_id)
    attached = group.attached_interfaces if group else None
    source = f"{rule.prefix_list} (contains {rule.cidr})" if rule.prefix_list else rule.cidr
    all_traffic = rule.protocol == "-1"
    port_range = "all traffic" if all_traffic else f"{rule.protocol} {rule.from_port}-{rule.to_port}"
    wider = all_traffic or rule.to_port > rule.from_port
    group_arn = f"arn:aws:ec2:{snapshot.region}:{account_id}:security-group/{rule.group_id}"
    return _finding(
        "sg_admin_port_open",
        severity=Severity.MEDIUM if attached == 0 else Severity.HIGH,
        risk_bonus=(5 if attached else 0) + (4 if all_traffic else 0),
        cis="5.4" if ":" in rule.cidr else "5.3",
        account_id=account_id,
        region=snapshot.region,
        resource_id=f"{rule.group_id}/{rule.rule_id}",
        resource_arn=f"arn:aws:ec2:{snapshot.region}:{account_id}:security-group-rule/{rule.rule_id}",
        evidence={
            "security_group": rule.group_id,
            "security_group_name": group.name if group else "",
            "rule_id": rule.rule_id,
            "rule_description": rule.description,
            "source": source,
            "allows": port_range,
            "admin_ports_exposed": exposed,
            "attached_network_interfaces": "unknown" if attached is None else attached,
        },
        action=ProposedAction(
            action_type=ActionType.SG_REVOKE_INGRESS,
            account_id=account_id,
            region=snapshot.region,
            resource_arn=group_arn,
            params={
                "group_id": rule.group_id,
                "rule_id": rule.rule_id,
                # Part of the approved digest: if somebody edits the rule, the approval no longer applies.
                "allows": port_range,
                "source": source,
            },
            summary=f"Remove inbound rule {rule.rule_id} ({port_range} from {source}) from {rule.group_id}",
            impact="Remote administration from the internet stops for anything that depends on this rule."
            + (
                f" The rule covers {port_range}, so every other port in it is closed to {source} too."
                if wider
                else ""
            ),
            rollback=f"Add an inbound rule to {rule.group_id}: {port_range} from {source}",
        ),
    )


# --- IAM ----------------------------------------------------------------------------------------------


def check_mfa(snapshot: IamSnapshot, account_id: str) -> CheckResult:
    result = CheckResult()
    for user in snapshot.users:
        if user.has_console_password and user.mfa_devices == 0:
            result.findings.append(
                _finding(
                    "iam_user_no_mfa",
                    severity=Severity.HIGH,
                    account_id=account_id,
                    region=GLOBAL,
                    resource_id=user.name,
                    resource_arn=user.arn,
                    evidence={"has_console_password": True, "mfa_devices": 0},
                    manual_steps=[
                        "Ask the user to sign in and register an MFA device, preferably a passkey or "
                        "security key.",
                        "If nobody uses the console password, delete the login profile instead.",
                        "Consider a policy that denies actions until the user signs in with MFA.",
                    ],
                )
            )
    result.coverage.append(coverage_for("iam_user_no_mfa", GLOBAL, len(snapshot.users), snapshot.user_gaps))
    return result


def check_old_keys(
    snapshot: IamSnapshot, account_id: str, max_age_days: int, now: datetime | None = None
) -> CheckResult:
    now = now or datetime.now(UTC)
    result = CheckResult()
    for key in snapshot.access_keys:
        age = (now - key.created_at).days
        if not key.active or age <= max_age_days:
            continue
        if not key.last_use_known:
            last_use, use_note = "could not be read", "Its last use could not be read, so find out first."
        elif key.last_used_at is None:
            last_use, use_note = "no recorded use", "AWS has no recorded use of it."
        else:
            idle = (now - key.last_used_at).days
            last_use, use_note = str(idle), f"It was last used {idle} days ago."
        result.findings.append(
            _finding(
                "iam_old_access_key",
                severity=Severity.MEDIUM,
                risk_bonus=min(20, age // 90 * 2),
                account_id=account_id,
                region=GLOBAL,
                resource_id=f"{key.user_name}/{key.key_id}",
                resource_arn=f"{key.user_arn}/access-key/{key.key_id}",
                evidence={
                    "user": key.user_name,
                    "access_key_id": key.key_id,
                    "age_days": age,
                    "limit_days": max_age_days,
                    "days_since_last_use": last_use,
                },
                action=ProposedAction(
                    action_type=ActionType.IAM_DEACTIVATE_KEY,
                    account_id=account_id,
                    region=GLOBAL,
                    resource_arn=key.user_arn,
                    params={"user_name": key.user_name, "access_key_id": key.key_id},
                    summary=f"Deactivate access key {key.key_id} of user {key.user_name}",
                    impact="Anything still signing requests with this key stops working. " + use_note,
                    rollback=f"Set access key {key.key_id} back to Active. The key is not deleted.",
                ),
            )
        )
    result.coverage.append(
        coverage_for("iam_old_access_key", GLOBAL, len(snapshot.access_keys), snapshot.key_gaps)
    )
    return result


def check_full_admin(snapshot: IamSnapshot, account_id: str) -> CheckResult:
    result = CheckResult()
    for grant in snapshot.admin_grants:
        is_role = grant.principal_type == "role"
        result.findings.append(
            _finding(
                "iam_full_admin",
                severity=Severity.MEDIUM if is_role else Severity.HIGH,
                account_id=account_id,
                region=GLOBAL,
                resource_id=f"{grant.principal_type}/{grant.principal_name}/{grant.policy_name}",
                resource_arn=f"{grant.principal_arn}#{grant.policy_kind}/{grant.policy_name}",
                evidence={
                    "principal_type": grant.principal_type,
                    "principal": grant.principal_name,
                    "policy": grant.policy_name,
                    "policy_kind": grant.policy_kind,
                },
                manual_steps=[
                    "Review which services this identity really uses with IAM last accessed information.",
                    "Attach a policy limited to those actions and test it.",
                    f"Remove {grant.policy_name} once the narrower policy works.",
                ],
            )
        )
    result.coverage.append(
        coverage_for("iam_full_admin", GLOBAL, snapshot.principals_checked, snapshot.policy_gaps)
    )
    return result


# --- Logging ------------------------------------------------------------------------------------------


def check_cloudtrail(snapshot: LoggingSnapshot, account_id: str) -> CheckResult:
    result = CheckResult()
    healthy = [
        t
        for t in snapshot.trails
        if t.multi_region and t.is_logging and t.records_management_events and not t.delivery_error
    ]
    if healthy:
        # One working multi-region trail covers the account, whatever the other trails do.
        result.coverage.append(
            Coverage(
                check_id="cloudtrail_not_logging",
                region=GLOBAL,
                status=CoverageStatus.ASSESSED,
                evaluated=len(snapshot.trails),
            )
        )
        return result

    for trail in snapshot.trails:
        if trail.is_logging and trail.delivery_error:
            result.findings.append(_delivery_finding(trail, account_id))
        if trail.is_logging is not False:
            continue
        result.findings.append(
            _finding(
                "cloudtrail_not_logging",
                severity=Severity.HIGH,
                risk_bonus=8 if trail.multi_region else 0,
                account_id=account_id,
                region=trail.home_region,
                resource_id=trail.name,
                resource_arn=trail.arn,
                evidence={"trail": trail.name, "is_logging": False, "multi_region": trail.multi_region},
                action=ProposedAction(
                    action_type=ActionType.CLOUDTRAIL_START_LOGGING,
                    account_id=account_id,
                    region=trail.home_region,
                    resource_arn=trail.arn,
                    params={"trail_arn": trail.arn},
                    summary=f"Start logging on trail {trail.name}",
                    impact="New events are delivered to the trail's existing S3 bucket, which adds a small "
                    "storage cost.",
                    rollback=f"Stop logging on trail {trail.name}",
                ),
            )
        )
    # Only claim that no suitable trail exists when everything needed to know that was readable.
    if not snapshot.gaps and not any(t.multi_region and t.records_management_events for t in snapshot.trails):
        result.findings.append(
            _finding(
                "cloudtrail_not_logging",
                severity=Severity.HIGH,
                account_id=account_id,
                region=GLOBAL,
                resource_id="account",
                resource_arn=f"arn:aws:cloudtrail::{account_id}:account",
                evidence={"trails_found": len(snapshot.trails), "multi_region_trail_exists": False},
                manual_steps=[
                    "Create a trail that applies to all regions and records all management events.",
                    "Deliver it to a dedicated bucket that blocks public access.",
                    "Turn on log file validation.",
                ],
            )
        )
    known = sum(1 for t in snapshot.trails if t.is_logging is not None)
    result.coverage.append(coverage_for("cloudtrail_not_logging", GLOBAL, known, snapshot.gaps))
    return result


def _delivery_finding(trail: TrailSnapshot, account_id: str) -> Finding:
    """The trail is switched on, but its log files do not arrive."""
    return _finding(
        "cloudtrail_not_logging",
        severity=Severity.HIGH,
        account_id=account_id,
        region=trail.home_region,
        resource_id=trail.name,
        resource_arn=trail.arn,
        evidence={"trail": trail.name, "is_logging": True, "latest_delivery_error": trail.delivery_error},
        manual_steps=[
            "Check that the trail's S3 bucket still exists and that its policy lets CloudTrail write to it.",
            "If the logs are encrypted, check that the key policy lets CloudTrail use the key.",
            "Confirm afterwards that new log files arrive in the bucket.",
        ],
    )
