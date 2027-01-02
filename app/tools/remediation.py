"""The only code that changes anything in AWS.

No agent and no prompt can reach it. It runs approved actions only, each with its own 15-minute credentials
that allow one operation on one resource.
"""

import json
from collections.abc import Callable
from typing import Any

import boto3

from app.config import Settings
from app.domain import ActionType, ProposedAction
from app.tools.aws import (
    AwsSession,
    assume_role_params,
    base_sts_client,
    check_account_allowed,
    read,
)
from app.tools.collectors import BPA_KEYS

CREDENTIAL_SECONDS = 900  # The shortest lifetime AWS allows.

PERMISSIONS = {
    ActionType.S3_BLOCK_PUBLIC_ACCESS: "s3:PutBucketPublicAccessBlock",
    ActionType.SG_REVOKE_INGRESS: "ec2:RevokeSecurityGroupIngress",
    ActionType.IAM_DEACTIVATE_KEY: "iam:UpdateAccessKey",
    ActionType.CLOUDTRAIL_START_LOGGING: "cloudtrail:StartLogging",
}


def session_policy(action: ProposedAction) -> dict[str, Any]:
    """Limits the assumed role to this one operation on this one resource."""
    resources = [action.resource_arn]
    if action.action_type == ActionType.SG_REVOKE_INGRESS:
        prefix = action.resource_arn.rsplit(":", 1)[0]
        resources.append(f"{prefix}:security-group-rule/{action.params['rule_id']}")
    return {
        "Version": "2012-10-17",
        "Statement": [{"Effect": "Allow", "Action": PERMISSIONS[action.action_type], "Resource": resources}],
    }


def open_fix_session(settings: Settings, action: ProposedAction, audit_id: str) -> AwsSession:
    check_account_allowed(settings, action.account_id)
    role_arn = settings.fix_role_arn_template.format(account_id=action.account_id)
    params = assume_role_params(settings, role_arn, f"fix-{audit_id}")
    params |= {"DurationSeconds": CREDENTIAL_SECONDS, "Policy": json.dumps(session_policy(action))}
    creds = read("AssumeRole", lambda: base_sts_client(settings).assume_role(**params))["Credentials"]
    session = boto3.Session(
        aws_access_key_id=creds["AccessKeyId"],
        aws_secret_access_key=creds["SecretAccessKey"],
        aws_session_token=creds["SessionToken"],
    )
    fix_session = AwsSession(session, action.account_id, settings.aws_endpoint_url)
    fix_session.verify_account()
    return fix_session


def _block_public_access(session: AwsSession, action: ProposedAction) -> None:
    session.client("s3", action.region).put_public_access_block(
        Bucket=action.params["bucket"],
        PublicAccessBlockConfiguration=dict.fromkeys(BPA_KEYS, True),
        ExpectedBucketOwner=action.account_id,
    )


def _revoke_ingress(session: AwsSession, action: ProposedAction) -> None:
    session.client("ec2", action.region).revoke_security_group_ingress(
        GroupId=action.params["group_id"], SecurityGroupRuleIds=[action.params["rule_id"]]
    )


def _deactivate_key(session: AwsSession, action: ProposedAction) -> None:
    session.client("iam").update_access_key(
        UserName=action.params["user_name"], AccessKeyId=action.params["access_key_id"], Status="Inactive"
    )


def _start_logging(session: AwsSession, action: ProposedAction) -> None:
    session.client("cloudtrail", action.region).start_logging(Name=action.params["trail_arn"])


APPLY: dict[ActionType, Callable[[AwsSession, ProposedAction], None]] = {
    ActionType.S3_BLOCK_PUBLIC_ACCESS: _block_public_access,
    ActionType.SG_REVOKE_INGRESS: _revoke_ingress,
    ActionType.IAM_DEACTIVATE_KEY: _deactivate_key,
    ActionType.CLOUDTRAIL_START_LOGGING: _start_logging,
}


def apply_action(settings: Settings, action: ProposedAction, audit_id: str) -> None:
    session = open_fix_session(settings, action, audit_id)
    read(PERMISSIONS[action.action_type], lambda: APPLY[action.action_type](session, action))
