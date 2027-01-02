"""Read-only tools the investigating agents may call.

A tool accepts only a resource that the current audit already flagged, so the model cannot wander through
the account. Every tool returns facts read from AWS, already cleaned and masked.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.domain import Domain, Finding
from app.llm.base import ToolCall, ToolSpec
from app.security.untrusted import sanitize, without_instructions
from app.tools.aws import AwsSession, paginate, read

ToolFunction = Callable[[AwsSession, Finding], Any]


@dataclass(frozen=True)
class ContextTool:
    name: str
    description: str
    run: ToolFunction


def _tags(items: list[dict[str, str]] | None) -> dict[str, str]:
    return {item["Key"]: item["Value"] for item in items or []}


def bucket_tags(session: AwsSession, finding: Finding) -> Any:
    s3 = session.client("s3")
    response = read(
        "GetBucketTagging", lambda: s3.get_bucket_tagging(Bucket=finding.resource_id), ("NoSuchTagSet",)
    )
    return {"tags": _tags((response or {}).get("TagSet"))}


def bucket_website(session: AwsSession, finding: Finding) -> Any:
    s3 = session.client("s3")
    response = read(
        "GetBucketWebsite",
        lambda: s3.get_bucket_website(Bucket=finding.resource_id),
        ("NoSuchWebsiteConfiguration",),
    )
    return {"hosts_a_website": response is not None}


def security_group_details(session: AwsSession, finding: Finding) -> Any:
    ec2 = session.client("ec2", finding.region)
    group_id = finding.evidence["security_group"]
    response = read("DescribeSecurityGroups", lambda: ec2.describe_security_groups(GroupIds=[group_id]))
    group = response["SecurityGroups"][0]
    return {"description": group.get("Description", ""), "tags": _tags(group.get("Tags"))}


def attached_resources(session: AwsSession, finding: Finding) -> Any:
    ec2 = session.client("ec2", finding.region)
    interfaces = paginate(
        ec2,
        "describe_network_interfaces",
        "NetworkInterfaces",
        Filters=[{"Name": "group-id", "Values": [finding.evidence["security_group"]]}],
    )
    return {
        "attached": [
            {
                "interface": item["NetworkInterfaceId"],
                "instance": item.get("Attachment", {}).get("InstanceId", "none"),
                "has_public_ip": bool(item.get("Association", {}).get("PublicIp")),
            }
            for item in interfaces[:10]
        ]
    }


def _user_name(finding: Finding) -> str:
    return finding.evidence.get("user") or finding.evidence.get("principal") or finding.resource_id


def _identity(finding: Finding) -> tuple[str, dict[str, str]]:
    kind = finding.evidence.get("principal_type", "user")
    return kind, {f"{kind.capitalize()}Name": _user_name(finding)}


def attached_policies(session: AwsSession, finding: Finding) -> Any:
    kind, argument = _identity(finding)
    policies = paginate(
        session.client("iam"), f"list_attached_{kind}_policies", "AttachedPolicies", **argument
    )
    return {"attached_policies": [policy["PolicyName"] for policy in policies]}


def identity_activity(session: AwsSession, finding: Finding) -> Any:
    iam = session.client("iam")
    kind, argument = _identity(finding)
    if kind == "user":
        user = read("GetUser", lambda: iam.get_user(**argument))["User"]
        last = user.get("PasswordLastUsed")
        return {"created": str(user["CreateDate"]), "password_last_used": str(last) if last else "never"}
    if kind == "role":
        role = read("GetRole", lambda: iam.get_role(**argument))["Role"]
        last = role.get("RoleLastUsed", {}).get("LastUsedDate")
        return {"created": str(role["CreateDate"]), "role_last_used": str(last) if last else "no record"}
    members = paginate(iam, "get_group", "Users", **argument)
    return {"group_members": [user["UserName"] for user in members]}


def trail_details(session: AwsSession, finding: Finding) -> Any:
    client = session.client("cloudtrail", finding.region if finding.region != "global" else "us-east-1")
    trails = read("DescribeTrails", lambda: client.describe_trails(trailNameList=[finding.resource_arn]))
    if not trails["trailList"]:
        return {"trail": "none"}
    trail = trails["trailList"][0]
    return {
        "log_bucket": trail.get("S3BucketName"),
        "log_file_validation": trail.get("LogFileValidationEnabled", False),
        "organization_trail": trail.get("IsOrganizationTrail", False),
    }


CONTEXT_TOOLS: dict[Domain, tuple[ContextTool, ...]] = {
    Domain.S3: (
        ContextTool("get_bucket_tags", "Tags of the bucket: owner, environment, purpose", bucket_tags),
        ContextTool("get_bucket_website", "Whether the bucket hosts a static website", bucket_website),
    ),
    Domain.NETWORK: (
        ContextTool(
            "get_security_group_details", "Description and tags of the group", security_group_details
        ),
        ContextTool("get_attached_resources", "Instances and public IPs using the group", attached_resources),
    ),
    Domain.IAM: (
        ContextTool("get_attached_policies", "Managed policies attached to the identity", attached_policies),
        ContextTool(
            "get_identity_activity", "Age and last use, or the members of a group", identity_activity
        ),
    ),
    Domain.LOGGING: (
        ContextTool("get_trail_details", "Log bucket and validation settings of the trail", trail_details),
    ),
}


class Toolbox:
    """The tools of one domain, limited to the findings given. Findings are addressed as F1, F2, ..."""

    def __init__(self, session: AwsSession, domain: Domain, findings: list[Finding]) -> None:
        self._session = session
        self._tools = {tool.name: tool for tool in CONTEXT_TOOLS[domain]}
        self.findings = {f"F{index}": finding for index, finding in enumerate(findings, start=1)}

    def specs(self) -> list[ToolSpec]:
        schema = {
            "type": "object",
            "properties": {
                "finding": {
                    "type": "string",
                    "enum": list(self.findings),
                    "description": "Which finding to investigate",
                }
            },
            "required": ["finding"],
            "additionalProperties": False,
        }
        return [ToolSpec(tool.name, tool.description, schema) for tool in self._tools.values()]

    def run(self, call: ToolCall) -> Any:
        tool = self._tools.get(call.name)
        finding = self.findings.get(str(call.arguments.get("finding")))
        if tool is None or finding is None:
            raise ValueError("Unknown tool or finding")
        result = sanitize(tool.run(self._session, finding))
        finding.context[call.name.removeprefix("get_")] = result
        return without_instructions(result)
