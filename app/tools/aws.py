"""AWS sessions and safe read calls."""

from collections.abc import Callable
from typing import Any

import boto3
import botocore.session
from botocore.config import Config
from botocore.credentials import RefreshableCredentials
from botocore.exceptions import BotoCoreError, ClientError

from app.config import Settings

CLIENT_CONFIG = Config(
    retries={"mode": "adaptive", "max_attempts": 6},
    connect_timeout=5,
    read_timeout=30,
    user_agent_extra="cloud-security-auditor/1.0",
)
GLOBAL_REGION = "us-east-1"


class AccountNotAllowedError(Exception):
    """The account is not on this deployment's allow-list."""


class WrongAccountError(Exception):
    """The assumed credentials belong to a different account than the one requested."""


class AwsReadError(Exception):
    """A read failed. ``code`` is safe to show to users."""

    def __init__(self, operation: str, code: str) -> None:
        super().__init__(f"{operation}: {code}")
        self.operation = operation
        self.code = code


def read(operation: str, call: Callable[[], Any], missing: tuple[str, ...] = ()) -> Any:
    """Run a read call. Returns None when AWS answers with a "does not exist" code in ``missing``."""
    try:
        return call()
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        if code in missing:
            return None
        raise AwsReadError(operation, code) from exc
    except BotoCoreError as exc:
        raise AwsReadError(operation, type(exc).__name__) from exc


def paginate(client: Any, operation: str, key: str, **kwargs: Any) -> list[dict[str, Any]]:
    """Collect every page of a list operation."""
    pages = client.get_paginator(operation).paginate(**kwargs)
    return read(operation, lambda: [item for page in pages for item in page.get(key, [])])


def check_account_allowed(settings: Settings, account_id: str) -> None:
    if account_id not in settings.allowed_account_ids:
        raise AccountNotAllowedError(f"Account {account_id} is not in ALLOWED_ACCOUNT_IDS")


class AwsSession:
    """Creates configured clients for one account."""

    def __init__(self, session: boto3.Session, account_id: str, endpoint_url: str | None = None) -> None:
        self._session = session
        self._endpoint_url = endpoint_url
        self.account_id = account_id

    def client(self, service: str, region: str = GLOBAL_REGION) -> Any:
        return self._session.client(
            service,
            region_name=region,
            endpoint_url=self._endpoint_url,
            config=CLIENT_CONFIG,
        )

    def verify_account(self) -> None:
        """Refuse to continue if the credentials point at another account."""
        actual = read("GetCallerIdentity", lambda: self.client("sts").get_caller_identity())["Account"]
        if actual != self.account_id:
            raise WrongAccountError(f"Expected account {self.account_id}, credentials are for {actual}")


def assume_role_params(settings: Settings, role_arn: str, session_name: str) -> dict[str, Any]:
    params: dict[str, Any] = {"RoleArn": role_arn, "RoleSessionName": session_name[:64]}
    if settings.aws_external_id:
        params["ExternalId"] = settings.aws_external_id.get_secret_value()
    return params


def base_sts_client(settings: Settings) -> Any:
    return boto3.client(
        "sts", region_name=GLOBAL_REGION, endpoint_url=settings.aws_endpoint_url, config=CLIENT_CONFIG
    )


def open_audit_session(settings: Settings, account_id: str, audit_id: str) -> AwsSession:
    """Assume the read-only role. Credentials refresh themselves, because a local LLM can be slow."""
    check_account_allowed(settings, account_id)
    role_arn = settings.audit_role_arn_template.format(account_id=account_id)
    sts = base_sts_client(settings)

    def refresh() -> dict[str, str]:
        params = assume_role_params(settings, role_arn, f"audit-{audit_id}")
        creds = read("AssumeRole", lambda: sts.assume_role(**params))["Credentials"]
        return {
            "access_key": creds["AccessKeyId"],
            "secret_key": creds["SecretAccessKey"],
            "token": creds["SessionToken"],
            "expiry_time": creds["Expiration"].isoformat(),
        }

    botocore_session = botocore.session.get_session()
    botocore_session._credentials = RefreshableCredentials.create_from_metadata(
        metadata=refresh(), refresh_using=refresh, method="sts-assume-role"
    )
    session = AwsSession(
        boto3.Session(botocore_session=botocore_session), account_id, settings.aws_endpoint_url
    )
    session.verify_account()
    return session
