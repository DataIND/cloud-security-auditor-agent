"""Builds the Markdown report. Code writes every number, heading and table."""

import re
from collections import Counter
from typing import Any

from app.checks.catalog import CHECKS
from app.domain import Coverage, CoverageStatus, Finding, Severity
from app.security.untrusted import clean_text, mask_secrets

NOT_REQUESTED = "Not requested"
SKIPPED_BY_PLANNER = "Skipped by the planner"
LEFT_OUT_REASONS = {NOT_REQUESTED, SKIPPED_BY_PLANNER}


def summary_facts(
    findings: list[Finding], statuses: dict[str, str], coverage: list[Coverage], resolved: list[str]
) -> dict[str, Any]:
    open_findings = [f for f in findings if statuses.get(f.fingerprint) != "accepted"]
    counts = Counter(f.severity.value for f in open_findings)
    incomplete = {c.check_id for c in coverage if c.status != CoverageStatus.ASSESSED}
    left_out = {c.check_id for c in coverage if set(c.reasons) & LEFT_OUT_REASONS}
    return {
        "open_findings": len(open_findings),
        "by_severity": {s.value: counts[s.value] for s in Severity if counts[s.value]},
        "new": sum(1 for f in open_findings if statuses.get(f.fingerprint) == "new"),
        "accepted_risks": len(findings) - len(open_findings),
        "resolved_since_last_audit": len(resolved),
        "checks_with_gaps": sorted(incomplete - left_out),
        "checks_left_out": sorted(left_out),
        "highest_severity": open_findings[0].severity.value if open_findings else "none",
        "most_important": [
            {"problem": f.title, "resource": f.resource_id, "severity": f.severity.value}
            for f in open_findings[:3]
        ],
    }


def totals(facts: dict[str, Any]) -> str:
    severities = ", ".join(f"{count} {name}" for name, count in facts["by_severity"].items())
    noun = "problem" if facts["open_findings"] == 1 else "problems"
    return f"The audit found {facts['open_findings']} open {noun} ({severities})."


def gap_note(facts: dict[str, Any]) -> str:
    notes = ""
    if gaps := len(facts["checks_with_gaps"]):
        notes += f" {_checks(gaps)} could not be completed, so problems may be missing here."
    if left_out := len(facts["checks_left_out"]):
        notes += f" {_checks(left_out)} did not run, because this audit did not include every area."
    return notes


def _checks(count: int) -> str:
    return f"{count} check" if count == 1 else f"{count} checks"


def template_summary(facts: dict[str, Any]) -> str:
    if not facts["open_findings"]:
        return "The completed checks found no open problems." + gap_note(facts)
    top = facts["most_important"][0]
    return f"{totals(facts)} Start with: {top['problem']} ({_inline(top['resource'])}).{gap_note(facts)}"


def _inline(value: Any) -> str:
    """Make a value from AWS safe inside Markdown text and tables."""
    if isinstance(value, dict):
        value = ", ".join(f"{key} = {item}" for key, item in value.items())
    elif isinstance(value, list):
        value = ", ".join(str(item) for item in value)
    text = mask_secrets(clean_text(str(value), limit=200))
    return re.sub(r"([\\`*_{}\[\]<>|#!])", r"\\\1", text)


def _code(value: Any) -> str:
    return "`" + mask_secrets(clean_text(str(value), limit=200)).replace("`", "'") + "`"


def render_report(
    audit: dict[str, Any], findings: list[dict[str, Any]], actions: list[dict[str, Any]]
) -> str:
    """Render from saved records, so the report always shows the current state of every fix."""
    lines = [
        f"# Security audit of AWS account {audit['account_id']}",
        "",
        f"- **Audit:** {audit['id']}",
        f"- **Regions:** {', '.join(audit['regions'])}",
        f"- **Started:** {audit['created_at']}",
        f"- **Status:** {audit['status']}",
        "",
        "## Summary",
        "",
        audit["summary"] or "",
        "",
    ]
    open_findings = [f for f in findings if f["status"] in {"new", "recurring"}]
    accepted = [f for f in findings if f["status"] == "accepted"]
    lines += ["## Open findings", ""]
    if open_findings:
        lines += ["| # | Severity | Problem | Resource | CIS | Status |", "|---|---|---|---|---|---|"]
        lines += [
            f"| {i} | {f['severity']} | {f['title']} | {_inline(f['resource_id'])} | {f['cis'] or '-'} "
            f"| {f['status']} |"
            for i, f in enumerate(open_findings, start=1)
        ]
    else:
        lines.append("No open findings.")
    lines.append("")
    by_finding = {action["finding_id"]: action for action in actions}
    for index, finding in enumerate(open_findings, start=1):
        lines += _finding_section(index, finding, by_finding.get(finding["id"]))
    if accepted:
        lines += ["## Accepted risks", ""]
        lines += [f"- {f['title']}: {_inline(f['resource_id'])} ({f['severity']})" for f in accepted]
        lines.append("")
    if audit["resolved_count"]:
        lines += ["## Resolved since the last audit", "", f"{audit['resolved_count']} findings are gone.", ""]
    lines += _coverage_section(audit["coverage"])
    return "\n".join(lines)


def _finding_section(index: int, finding: dict[str, Any], action: dict[str, Any] | None) -> list[str]:
    explanation = finding["explanation"]
    lines = [
        f"### {index}. {finding['title']}",
        "",
        f"**Resource:** {_code(finding['resource_arn'])}  ",
        f"**Severity:** {finding['severity']} (risk score {finding['risk_score']})",
        "",
        explanation["risk"],
        "",
        "**Evidence**",
        "",
        *[f"- {_inline(key)}: {_inline(value)}" for key, value in finding["evidence"].items()],
        "",
    ]
    if action:
        outcome = f" - {_inline(action['result'])}" if action["result"] else ""
        lines += [
            f"**How to fix:** {_inline(action['summary'])} ({action['status']}{outcome})",
            "",
            f"**Effect of the fix:** {_inline(action['impact'])}",
            "",
        ]
    elif finding["manual_steps"]:
        lines += ["**How to fix**", ""]
        lines += [f"{n}. {_inline(step)}" for n, step in enumerate(finding["manual_steps"], start=1)]
        lines.append("")
    if explanation["source"] == "llm":
        # The steps above come from code. This is only a comment on them.
        lines += [f"**Advice (written by AI):** {explanation['advice']}", ""]
    if explanation["citations"]:
        lines += ["**Guidance**", ""]
        lines += [f"- {c['quote']} ([{c['title']}]({c['url']}))" for c in explanation["citations"]]
        lines.append("")
    return lines


def _coverage_section(coverage: list[dict[str, Any]]) -> list[str]:
    lines = ["## Coverage", "", "| Check | Region | Result | Resources | Gaps |", "|---|---|---|---|---|"]
    for item in sorted(coverage, key=lambda c: (c["check_id"], c["region"])):
        title = CHECKS[item["check_id"]].title
        gaps = "; ".join(_inline(reason) for reason in item["reasons"][:5]) or "-"
        status = item["status"].replace("_", " ")
        lines.append(f"| {title} | {item['region']} | {status} | {item['evaluated']} | {gaps} |")
    return [*lines, ""]
