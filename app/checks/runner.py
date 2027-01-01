"""Collect and check one domain. This is the only entry point the other layers use."""

from app.checks import rules
from app.checks.catalog import checks_for
from app.config import Settings
from app.domain import CheckResult, Coverage, CoverageStatus, Domain
from app.tools import collectors
from app.tools.aws import AwsSession


def run_domain(
    session: AwsSession, domain: Domain, regions: list[str], settings: Settings, only: str | None = None
) -> CheckResult:
    """``only`` limits S3 to one bucket and IAM to one user."""
    account_id = session.account_id
    result = CheckResult()
    match domain:
        case Domain.S3:
            result.merge(rules.check_public_buckets(collectors.collect_s3(session, only), account_id))
        case Domain.NETWORK:
            ports = [int(port) for port in settings.admin_ports]
            for region in regions:
                network = collectors.collect_network(session, region)
                result.merge(rules.check_admin_ports(network, account_id, ports))
        case Domain.IAM:
            iam = collectors.collect_iam(session, only)
            result.merge(rules.check_mfa(iam, account_id))
            result.merge(rules.check_old_keys(iam, account_id, settings.access_key_max_age_days))
            if only is None:
                result.merge(rules.check_full_admin(iam, account_id))
        case Domain.LOGGING:
            trails = collectors.collect_logging(session, regions)
            result.merge(rules.check_cloudtrail(trails, account_id))
    return result


def not_assessed(domain: Domain, reason: str) -> list[Coverage]:
    """Coverage entries for a domain nobody looked at."""
    return [
        Coverage(check_id=spec.id, region="all", status=CoverageStatus.NOT_ASSESSED, reasons=[reason])
        for spec in checks_for(domain)
    ]
