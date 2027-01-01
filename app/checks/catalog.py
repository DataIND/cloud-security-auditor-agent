"""Catalogue of every check, with the metadata other layers need."""

from dataclasses import dataclass

from app.domain import Coverage, CoverageStatus, Domain


@dataclass(frozen=True)
class CheckSpec:
    id: str
    title: str
    domain: Domain
    cis: str | None
    guidance_query: str
    """Search query used to find official guidance for this check."""
    risk: str
    """Plain explanation used whenever the LLM is unavailable or its text fails verification."""


CHECKS: dict[str, CheckSpec] = {
    spec.id: spec
    for spec in (
        CheckSpec(
            id="s3_public_bucket",
            title="S3 bucket is publicly accessible",
            domain=Domain.S3,
            cis="2.1.4",
            guidance_query="block public access to an S3 bucket exposed by its bucket policy or ACL",
            risk="Anyone on the internet can reach this bucket, so its contents can be read, and in some "
            "configurations changed, without credentials.",
        ),
        CheckSpec(
            id="s3_object_acls_allowed",
            title="S3 bucket allows single objects to be made public",
            domain=Domain.S3,
            cis="2.1.4",
            guidance_query="disable ACLs with S3 Object Ownership and turn on Block Public Access",
            risk="The bucket itself is not public, but an object ACL can still make single files in it "
            "public, by mistake or on purpose, and no setting prevents that.",
        ),
        CheckSpec(
            id="sg_admin_port_open",
            title="Administration port is open to the internet",
            domain=Domain.NETWORK,
            cis="5.3",
            guidance_query="security group allows SSH port 22 or RDP port 3389 from 0.0.0.0/0",
            risk="Remote administration is reachable from any address, which invites password guessing and "
            "exploitation of the remote access service.",
        ),
        CheckSpec(
            id="iam_user_no_mfa",
            title="Console user has no MFA device",
            domain=Domain.IAM,
            cis="1.9",
            guidance_query="enable multi-factor authentication MFA for IAM users with a console password",
            risk="A stolen or guessed password is enough to sign in as this user, because no second factor "
            "is required.",
        ),
        CheckSpec(
            id="iam_old_access_key",
            title="Access key is past its age limit",
            domain=Domain.IAM,
            cis="1.13",
            guidance_query="rotate and deactivate old IAM access keys after 90 days",
            risk="Long-lived keys have had more time to leak through code, logs or old machines, and they "
            "keep working until someone deactivates them.",
        ),
        CheckSpec(
            id="iam_full_admin",
            title="Full administrator policy is attached",
            domain=Domain.IAM,
            cis=None,
            guidance_query="least privilege instead of full administrator policy allowing all actions",
            risk="Anyone who controls this identity controls the whole account, so one compromise has the "
            "largest possible impact.",
        ),
        CheckSpec(
            id="cloudtrail_not_logging",
            title="CloudTrail is not recording account activity",
            domain=Domain.LOGGING,
            cis="3.1",
            guidance_query="enable CloudTrail logging with a multi-region trail for management events",
            risk="Account activity is not being recorded everywhere, so an incident could go unnoticed and "
            "could not be reconstructed afterwards.",
        ),
    )
}


def checks_for(domain: Domain) -> list[CheckSpec]:
    return [spec for spec in CHECKS.values() if spec.domain == domain]


def was_assessed(check_id: str, region: str, coverage: list[Coverage], regions: list[str]) -> bool:
    """Did an audit of ``regions`` completely check the place where a finding of this check was found?"""
    domain = CHECKS[check_id].domain
    regional = domain in {Domain.NETWORK, Domain.LOGGING} and region != "global"
    if regional and region not in regions:
        return False
    entries = [c for c in coverage if c.check_id == check_id and c.region in {region, "global", "all"}]
    return bool(entries) and all(c.status == CoverageStatus.ASSESSED for c in entries)
