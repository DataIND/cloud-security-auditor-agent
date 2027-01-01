import os

# Set before anything reads settings or creates a boto3 client.
os.environ.update(
    {
        "ENVIRONMENT": "test",
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_DEFAULT_REGION": "us-east-1",
        "ALLOWED_ACCOUNT_IDS": "123456789012",
        "LLM_PROVIDER": "none",
        "QDRANT_URL": "none",
        "RERANKER_MODEL": "none",
    }
)

import pytest
from moto import mock_aws

from app.config import Settings
from app.tools.aws import AwsSession, open_audit_session
from evals.lab import REGION, age_old_key, build_lab

ACCOUNT = "123456789012"


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, qdrant_url=None)


@pytest.fixture
def aws():
    with mock_aws():
        yield


@pytest.fixture
def session(aws, settings) -> AwsSession:
    """Read-only session for an empty mock account."""
    return open_audit_session(settings, ACCOUNT, "test")


@pytest.fixture
def lab(session) -> AwsSession:
    """Read-only session for the vulnerable lab account."""
    build_lab(lambda service: session.client(service, REGION))
    age_old_key(ACCOUNT)
    return session
