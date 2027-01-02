"""Command line tools: ``python -m app.cli --help``."""

import argparse
import json

from app.config import Settings, get_settings
from app.domain import Domain
from app.security.auth import Role, create_token


def _token(args: argparse.Namespace, settings: Settings) -> None:
    print(create_token(settings, args.user, args.role, args.account or ["*"], args.hours))


def _check_llm(args: argparse.Namespace, settings: Settings) -> None:
    """Send one small structured request, to prove that the configured model works."""
    from pydantic import BaseModel, Field

    from app.llm.base import LLMError
    from app.llm.client import build_client
    from app.llm.providers import build_model

    class Ping(BaseModel):
        color: str = Field(description="a color name")

    client = build_client(settings, build_model(settings))
    try:
        answer = client.structured("check", "Answer the question.", "What color is a clear sky?", Ping)
    except LLMError as exc:
        raise SystemExit(f"{settings.llm_provider}/{settings.llm_model} does not work: {exc}") from exc
    print(f"{settings.llm_provider}/{settings.llm_model} works: {answer.color} ({client.budget.used})")


def _scan(args: argparse.Namespace, settings: Settings) -> None:
    """Run the checks once and print the findings. Needs no database, queue or LLM."""
    from app.checks.runner import run_domain
    from app.tools.aws import open_audit_session

    session = open_audit_session(settings, args.account_id, "cli")
    domains = [Domain(d) for d in args.domain or list(Domain)]
    regions = args.region or settings.default_regions
    results = [run_domain(session, domain, regions, settings) for domain in domains]
    print(json.dumps([r.model_dump(mode="json") for r in results], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="app.cli")
    commands = parser.add_subparsers(required=True)

    token = commands.add_parser("create-token", help="create an API token for local use")
    token.add_argument("--user", required=True)
    token.add_argument("--role", action="append", required=True, choices=list(Role))
    token.add_argument("--account", action="append", help="account ID, repeatable (default: all)")
    token.add_argument("--hours", type=int, default=8)
    token.set_defaults(run=_token)

    check = commands.add_parser("check-llm", help="test the configured model")
    check.set_defaults(run=_check_llm)

    scan = commands.add_parser("scan", help="run the checks and print the findings as JSON")
    scan.add_argument("account_id")
    scan.add_argument("--region", action="append")
    scan.add_argument("--domain", action="append", choices=list(Domain))
    scan.set_defaults(run=_scan)

    args = parser.parse_args()
    args.run(args, get_settings())


if __name__ == "__main__":
    main()
