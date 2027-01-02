"""The MCP server: what it offers, and that it cannot change anything."""

import asyncio
import json
import os
import sys

import pytest
from mcp import StdioServerParameters
from mcp.client import Client
from mcp.client.stdio import stdio_client
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import mcp_server
from app.db.models import Audit, Base, utc_now


def call(name=None, **arguments):
    async def run():
        async with Client(mcp_server.server) as client:
            return await (client.call_tool(name, arguments) if name else client.list_tools())

    return asyncio.run(run())


def test_every_tool_is_read_only():
    tools = call().tools
    assert {t.name for t in tools} == {
        "list_checks",
        "scan_area",
        "search_guidance",
        "list_audits",
        "get_findings",
    }
    assert all(t.annotations.read_only_hint for t in tools)


def test_scan_masks_secrets_and_labels_data(lab):
    result = call("scan_area", account_id="123456789012", area="iam")
    text = result.content[0].text
    assert json.loads(text)["note"] == mcp_server.NOTE
    assert "AKIA" not in text or "****" in text


def test_scan_says_how_many_findings_there_are(lab, monkeypatch):
    monkeypatch.setattr(mcp_server, "MAX_FINDINGS", 2)
    data = json.loads(call("scan_area", account_id="123456789012", area="iam").content[0].text)
    assert (data["total_findings"], data["truncated"], len(data["findings"])) == (4, True, 2)


def test_scan_refuses_other_accounts_and_says_why(aws):
    result = call("scan_area", account_id="999999999999", area="s3")
    assert result.is_error
    assert "not in ALLOWED_ACCOUNT_IDS" in result.content[0].text


def test_missing_results_never_look_like_a_clean_account(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/test.db")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(mcp_server, "transaction", sessionmaker(engine, expire_on_commit=False).begin)
    with mcp_server.transaction() as db:
        db.add(
            Audit(
                id="a",
                account_id="123456789012",
                regions=[],
                domains=[],
                requested_by="ann",
                idempotency_key="k",
                request_hash="h",
            )
        )
    for audit_id, reason in (("missing", "no audit with this ID"), ("a", "it is queued")):
        result = call("get_findings", audit_id=audit_id)
        assert result.is_error
        assert reason in result.content[0].text
    with mcp_server.transaction() as db:
        db.get_one(Audit, "a").results_at = utc_now()
    assert json.loads(call("get_findings", audit_id="a").content[0].text)["findings"] == []
    engine.dispose()


def test_server_works_as_a_separate_program():
    """Anything else printed to stdout, such as a log line, would break the protocol."""
    parameters = StdioServerParameters(
        command=sys.executable, args=["-m", "app.mcp_server"], env=dict(os.environ), cwd=os.getcwd()
    )

    async def run():
        async with Client(stdio_client(parameters)) as client:
            return await client.call_tool("list_checks", {})

    assert "s3_public_bucket" in str(asyncio.run(run()).content)


@pytest.mark.parametrize("question", ["rotate access keys"])
def test_guidance_names_its_source(question):
    assert "https://docs.aws.amazon.com/" in call("search_guidance", question=question).content[0].text
