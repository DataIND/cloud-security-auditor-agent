"""Read-only collectors.

Each collector turns AWS responses into a small typed snapshot. A read that fails is recorded as a gap on
the snapshot, so a missing permission can never look like a clean result. ``only`` limits the detailed reads
to one resource, which is how a fix is checked without reading the whole account again.
"""

import json
from datetime import datetime
from functools import partial
from ipaddress import ip_network
from typing import Any

from pydantic import BaseModel, Field

from app.tools.aws import AwsReadError, AwsSession, paginate, read

PUBLIC_GRANTEES = {
    "http://acs.amazonaws.com/groups/global/AllUsers": "AllUsers",
    "http://acs.amazonaws.com/groups/global/AuthenticatedUsers": "AuthenticatedUsers",
}
BPA_KEYS = ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")


# --- S3 -----------------------------------------------------------------------------------------------


class BucketSnapshot(BaseModel):
    name: str
    region: str = "us-east-1"
    block_public_access: dict[str, bool] | None = None
    policy_is_public: bool | None = None
    public_acl_grants: list[str] | None = None
    acls_disabled: bool = False
    gaps: list[str] = Field(default_factory=list)


class S3Snapshot(BaseModel):
    account_block_public_access: dict[str, bool] | None = None
    buckets: list[BucketSnapshot] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


def _bpa(config: dict[str, Any] | None) -> dict[str, bool]:
    return {key: bool((config or {}).get(key, False)) for key in BPA_KEYS}


def collect_s3(session: AwsSession, only: str | None = None) -> S3Snapshot:
    snapshot = S3Snapshot()
    s3 = session.client("s3")
    try:
        response = read(
            "GetAccountPublicAccessBlock",
            lambda: session.client("s3control").get_public_access_block(AccountId=session.account_id),
            missing=("NoSuchPublicAccessBlockConfiguration",),
        )
        snapshot.account_block_public_access = _bpa((response or {}).get("PublicAccessBlockConfiguration"))
    except AwsReadError as exc:
        # Unknown account settings are treated as "off", so they can never hide a public bucket.
        if only is None:
            snapshot.gaps.append(str(exc))
    try:
        buckets = paginate(s3, "list_buckets", "Buckets")
    except AwsReadError as exc:
        snapshot.gaps.append(str(exc))
        return snapshot
    snapshot.buckets = [
        _collect_bucket(s3, bucket["Name"]) for bucket in buckets if only in (None, bucket["Name"])
    ]
    return snapshot


def _collect_bucket(s3: Any, name: str) -> BucketSnapshot:
    bucket = BucketSnapshot(name=name)

    def attempt(operation: str, call: Any, missing: tuple[str, ...] = ()) -> tuple[bool, dict[str, Any]]:
        try:
            return True, read(operation, call, missing) or {}
        except AwsReadError as exc:
            bucket.gaps.append(f"{name}: {exc}")
            return False, {}

    ok, location = attempt("GetBucketLocation", lambda: s3.get_bucket_location(Bucket=name))
    if ok:
        region = location.get("LocationConstraint") or "us-east-1"
        bucket.region = "eu-west-1" if region == "EU" else region

    ok, response = attempt(
        "GetPublicAccessBlock",
        lambda: s3.get_public_access_block(Bucket=name),
        ("NoSuchPublicAccessBlockConfiguration",),
    )
    if ok:
        bucket.block_public_access = _bpa(response.get("PublicAccessBlockConfiguration"))

    ok, response = attempt(
        "GetBucketPolicyStatus", lambda: s3.get_bucket_policy_status(Bucket=name), ("NoSuchBucketPolicy",)
    )
    if ok:
        bucket.policy_is_public = bool(response.get("PolicyStatus", {}).get("IsPublic", False))

    ok, response = attempt(
        "GetBucketOwnershipControls",
        lambda: s3.get_bucket_ownership_controls(Bucket=name),
        ("OwnershipControlsNotFoundError",),
    )
    if ok:
        rules = response.get("OwnershipControls", {}).get("Rules", [])
        bucket.acls_disabled = any(r.get("ObjectOwnership") == "BucketOwnerEnforced" for r in rules)

    ok, response = attempt("GetBucketAcl", lambda: s3.get_bucket_acl(Bucket=name))
    if ok:
        bucket.public_acl_grants = [
            f"{PUBLIC_GRANTEES[grant['Grantee']['URI']]}:{grant['Permission']}"
            for grant in response.get("Grants", [])
            if grant.get("Grantee", {}).get("URI") in PUBLIC_GRANTEES
        ]
    return bucket


# --- Network ------------------------------------------------------------------------------------------


class IngressRule(BaseModel):
    rule_id: str
    group_id: str
    protocol: str
    from_port: int
    to_port: int
    cidr: str
    prefix_list: str = ""
    """Set when the source is a managed prefix list. ``cidr`` is then its widest entry."""
    description: str = ""


class SecurityGroupSnapshot(BaseModel):
    group_id: str
    name: str
    vpc_id: str = ""
    attached_interfaces: int | None = None


class NetworkSnapshot(BaseModel):
    region: str
    groups: dict[str, SecurityGroupSnapshot] = Field(default_factory=dict)
    ingress_rules: list[IngressRule] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


def collect_network(session: AwsSession, region: str) -> NetworkSnapshot:
    snapshot = NetworkSnapshot(region=region)
    ec2 = session.client("ec2", region)
    try:
        for group in paginate(ec2, "describe_security_groups", "SecurityGroups"):
            snapshot.groups[group["GroupId"]] = SecurityGroupSnapshot(
                group_id=group["GroupId"], name=group.get("GroupName", ""), vpc_id=group.get("VpcId", "")
            )
        prefix_lists: dict[str, str | None] = {}
        for rule in paginate(ec2, "describe_security_group_rules", "SecurityGroupRules"):
            if rule.get("IsEgress"):
                continue
            cidr = rule.get("CidrIpv4") or rule.get("CidrIpv6")
            prefix_list = rule.get("PrefixListId", "")
            if prefix_list:
                if prefix_list not in prefix_lists:
                    prefix_lists[prefix_list] = _widest_entry(ec2, prefix_list, snapshot)
                cidr = prefix_lists[prefix_list]
            if not cidr:
                continue  # The source is another security group, or an empty list.
            snapshot.ingress_rules.append(
                IngressRule(
                    rule_id=rule["SecurityGroupRuleId"],
                    group_id=rule["GroupId"],
                    protocol=str(rule.get("IpProtocol", "-1")),
                    from_port=rule.get("FromPort", -1),
                    to_port=rule.get("ToPort", -1),
                    cidr=cidr,
                    prefix_list=prefix_list,
                    description=rule.get("Description", ""),
                )
            )
    except AwsReadError as exc:
        snapshot.gaps.append(str(exc))
        return snapshot
    try:
        counts = dict.fromkeys(snapshot.groups, 0)
        for interface in paginate(ec2, "describe_network_interfaces", "NetworkInterfaces"):
            for group in interface.get("Groups", []):
                counts[group["GroupId"]] = counts.get(group["GroupId"], 0) + 1
        for group_id, count in counts.items():
            if group_id in snapshot.groups:
                snapshot.groups[group_id].attached_interfaces = count
    except AwsReadError:
        pass  # Only used to rank risk. The evidence then says "unknown".
    return snapshot


def _widest_entry(ec2: Any, prefix_list: str, snapshot: NetworkSnapshot) -> str | None:
    try:
        entries = paginate(ec2, "get_managed_prefix_list_entries", "Entries", PrefixListId=prefix_list)
    except AwsReadError as exc:
        snapshot.gaps.append(f"{prefix_list}: {exc}")
        return None
    return min(
        (e["Cidr"] for e in entries), key=lambda c: ip_network(c, strict=False).prefixlen, default=None
    )


# --- IAM ----------------------------------------------------------------------------------------------


class AccessKeySnapshot(BaseModel):
    user_name: str
    user_arn: str
    key_id: str
    active: bool
    created_at: datetime
    last_used_at: datetime | None = None
    last_use_known: bool = True


class UserSnapshot(BaseModel):
    name: str
    arn: str
    has_console_password: bool | None = None
    mfa_devices: int | None = None


class AdminGrant(BaseModel):
    principal_type: str
    principal_name: str
    principal_arn: str
    policy_name: str
    policy_kind: str


class IamSnapshot(BaseModel):
    users: list[UserSnapshot] = Field(default_factory=list)
    access_keys: list[AccessKeySnapshot] = Field(default_factory=list)
    admin_grants: list[AdminGrant] = Field(default_factory=list)
    principals_checked: int = 0
    user_gaps: list[str] = Field(default_factory=list)
    key_gaps: list[str] = Field(default_factory=list)
    policy_gaps: list[str] = Field(default_factory=list)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def is_full_admin(document: dict[str, Any] | str) -> bool:
    """True when a policy unconditionally allows every action on every resource.

    "Everything except ..." counts as well, unless IAM itself is excluded: whoever can change IAM can grant
    themselves the rest.
    """
    if isinstance(document, str):
        document = json.loads(document)
    for statement in _as_list(document.get("Statement")):
        if statement.get("Effect") != "Allow" or statement.get("Condition"):
            continue
        actions = {str(action) for action in _as_list(statement.get("Action"))}
        excluded = {str(action).lower() for action in _as_list(statement.get("NotAction"))}
        everything = bool(actions & {"*", "*:*"}) or bool(excluded and not excluded & {"*", "*:*", "iam:*"})
        if everything and "*" in _as_list(statement.get("Resource")):
            return True
    return False


def collect_iam(session: AwsSession, only_user: str | None = None) -> IamSnapshot:
    snapshot = IamSnapshot()
    iam = session.client("iam")
    try:
        users = paginate(iam, "list_users", "Users")
    except AwsReadError as exc:
        snapshot.user_gaps.append(str(exc))
        snapshot.key_gaps.append(str(exc))
        users = []
    for user in users:
        if only_user in (None, user["UserName"]):
            _collect_user(iam, user, snapshot)
    if only_user is None:
        _collect_admin_grants(iam, snapshot)
    return snapshot


def _collect_user(iam: Any, user: dict[str, Any], snapshot: IamSnapshot) -> None:
    name, arn = user["UserName"], user["Arn"]
    try:
        profile = read("GetLoginProfile", lambda: iam.get_login_profile(UserName=name), ("NoSuchEntity",))
        devices = paginate(iam, "list_mfa_devices", "MFADevices", UserName=name)
        snapshot.users.append(
            UserSnapshot(name=name, arn=arn, has_console_password=bool(profile), mfa_devices=len(devices))
        )
    except AwsReadError as exc:
        snapshot.user_gaps.append(f"{name}: {exc}")
    try:
        for key in paginate(iam, "list_access_keys", "AccessKeyMetadata", UserName=name):
            active = key["Status"] == "Active"
            known, last_used_at = _last_used(iam, key["AccessKeyId"]) if active else (False, None)
            snapshot.access_keys.append(
                AccessKeySnapshot(
                    user_name=name,
                    user_arn=arn,
                    key_id=key["AccessKeyId"],
                    active=active,
                    created_at=key["CreateDate"],
                    last_used_at=last_used_at,
                    last_use_known=known,
                )
            )
    except AwsReadError as exc:
        snapshot.key_gaps.append(f"{name}: {exc}")


def _last_used(iam: Any, key_id: str) -> tuple[bool, datetime | None]:
    """Whether AWS answered, and the date. People decide on this, so "unknown" must not read as "unused"."""
    try:
        response = read("GetAccessKeyLastUsed", lambda: iam.get_access_key_last_used(AccessKeyId=key_id))
        return True, response.get("AccessKeyLastUsed", {}).get("LastUsedDate")
    except AwsReadError:
        return False, None


def _collect_admin_grants(iam: Any, snapshot: IamSnapshot) -> None:
    try:
        pages = read(
            "GetAccountAuthorizationDetails",
            lambda: list(iam.get_paginator("get_account_authorization_details").paginate()),
        )
    except AwsReadError as exc:
        snapshot.policy_gaps.append(str(exc))
        return
    admin_policies: set[str] = set()
    for page in pages:
        for policy in page.get("Policies", []):
            for version in policy.get("PolicyVersionList", []):
                if version.get("IsDefaultVersion") and is_full_admin(version.get("Document", {})):
                    admin_policies.add(policy["Arn"])
    kinds = (
        ("user", "UserDetailList", "UserName", "UserPolicyList"),
        ("group", "GroupDetailList", "GroupName", "GroupPolicyList"),
        ("role", "RoleDetailList", "RoleName", "RolePolicyList"),
    )
    for page in pages:
        for kind, list_key, name_key, inline_key in kinds:
            for principal in page.get(list_key, []):
                if principal.get("Path", "").startswith("/aws-service-role/"):
                    continue
                snapshot.principals_checked += 1
                grants = [
                    (policy["PolicyName"], "managed")
                    for policy in principal.get("AttachedManagedPolicies", [])
                    if policy["PolicyArn"] in admin_policies
                    or policy["PolicyArn"].endswith(":iam::aws:policy/AdministratorAccess")
                ]
                grants += [
                    (policy["PolicyName"], "inline")
                    for policy in principal.get(inline_key, [])
                    if is_full_admin(policy.get("PolicyDocument", {}))
                ]
                snapshot.admin_grants += [
                    AdminGrant(
                        principal_type=kind,
                        principal_name=principal[name_key],
                        principal_arn=principal["Arn"],
                        policy_name=policy_name,
                        policy_kind=policy_kind,
                    )
                    for policy_name, policy_kind in grants
                ]


# --- Logging ------------------------------------------------------------------------------------------


class TrailSnapshot(BaseModel):
    name: str
    arn: str
    home_region: str
    multi_region: bool
    is_logging: bool | None = None
    delivery_error: str = ""
    records_management_events: bool | None = None


class LoggingSnapshot(BaseModel):
    trails: list[TrailSnapshot] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


def collect_logging(session: AwsSession, regions: list[str]) -> LoggingSnapshot:
    snapshot = LoggingSnapshot()
    found: dict[str, dict[str, Any]] = {}
    for region in regions:
        client = session.client("cloudtrail", region)
        try:
            response = read("DescribeTrails", partial(client.describe_trails, includeShadowTrails=True))
            found.update({trail["TrailARN"]: trail for trail in response.get("trailList", [])})
        except AwsReadError as exc:
            snapshot.gaps.append(f"{region}: {exc}")
    for arn, trail in found.items():
        item = TrailSnapshot(
            name=trail["Name"],
            arn=arn,
            home_region=trail.get("HomeRegion") or arn.split(":")[3],
            multi_region=bool(trail.get("IsMultiRegionTrail")),
        )
        client = session.client("cloudtrail", item.home_region)
        try:
            status = read("GetTrailStatus", partial(client.get_trail_status, Name=arn))
            item.is_logging = bool(status.get("IsLogging"))
            item.delivery_error = status.get("LatestDeliveryError") or ""
            selectors = read("GetEventSelectors", partial(client.get_event_selectors, TrailName=arn))
            item.records_management_events = _records_management_events(selectors)
        except AwsReadError as exc:
            snapshot.gaps.append(f"{item.name}: {exc}")
        snapshot.trails.append(item)
    return snapshot


def _records_management_events(response: dict[str, Any]) -> bool:
    """True when the trail records both read and write management events."""
    for selector in response.get("EventSelectors") or []:
        if selector.get("IncludeManagementEvents") and selector.get("ReadWriteType", "All") == "All":
            return True
    for selector in response.get("AdvancedEventSelectors") or []:
        fields = {f["Field"]: f for f in selector.get("FieldSelectors", [])}
        if "Management" in fields.get("eventCategory", {}).get("Equals", []) and "readOnly" not in fields:
            return True
    # A new trail with no selectors records all management events.
    return not response.get("EventSelectors") and not response.get("AdvancedEventSelectors")
