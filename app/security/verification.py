"""Checks on model-written text, done in code.

These rules decide whether text may be published. The LLM critic runs in addition to them and can only ask
for a rewrite.
"""

import json
import re
from typing import Any

from app.security.untrusted import sanitize

IDENTIFIER = re.compile(
    r"arn:aws[\w:/\-.*#]+"
    r"|\b(?:sg|sgr|i|vpc|subnet|eni|ami|vol|snap)-[0-9a-f]{6,}\b"
    r"|\b(?:AKIA|ASIA)[A-Z0-9*]{8,}\b"
    r"|\b\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?\b"
)
NUMBER = re.compile(r"(?<![\w.\-])\d+(?:\.\d+)?(?![\w\-]|\.\d)")
CALLED_SAFE = re.compile(
    r"(?i)\b(?:is|are|was|were|as|considered|deemed|already|completely|perfectly)\s+"
    r"(?:safe|secure|compliant|approved|acceptable|harmless|intentional|intended)\b"
)
# "Apply the fix so that the bucket is secure" describes the goal, not the current state.
GOAL = re.compile(r"(?i)\b(?:so|ensure|ensures|until|once|when|if|whether|confirm|verify|make sure)\b[^.;]*$")
DOWNPLAYS = re.compile(
    r"(?i)\b(?:needs?|requires?) no (?:further )?(?:action|fix|change|remediation)s?\b"
    r"|\bno (?:further )?(?:action|fix|change|remediation)s? (?:is |are )?(?:needed|required|necessary)\b"
    r"|\bfalse positive\b|\b(?:can|may|should) be (?:safely )?ignored\b|\bnot an? (?:risk|problem|concern)\b"
    r"|\bby design\b|\bon purpose\b|\bsigned off\b|\bapproved by\b|\baccepted risk\b"
    r"|\b(?:leave|keep) (?:it|this|that|them|the [\w ]{1,30}?) "
    r"(?:as (?:it|they) (?:is|are)|unchanged|open|public)\b"
)
# The state of a fix, which is not a statement about the finding.
FIX_APPROVED = re.compile(
    r"(?i)\bfix(?:es)? (?:is|are|was|were|has been|have been) approved(?: by [\w@.\-]+)?"
)
COUNTS = re.compile(
    r"(?i)\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozens?)\s+"
    r"(?:[\w-]+\s+){0,2}?(?:critical|high|medium|low|findings?|problems?|issues?|checks?|risks?)\b"
)


def downplays(text: str) -> bool:
    text = FIX_APPROVED.sub("", text)
    called_safe = any(not GOAL.search(text[: m.start()]) for m in CALLED_SAFE.finditer(text))
    return called_safe or bool(DOWNPLAYS.search(text))


def states_counts(text: str) -> bool:
    """Code writes the totals of a report, because a model can swap two correct numbers."""
    return bool(COUNTS.search(text))


def unsupported_facts(text: str, sources: list[Any], min_number: int = 10) -> list[str]:
    """Identifiers and numbers in the text that appear in none of the sources.

    Numbers below ``min_number`` are skipped by default, because ordinary prose uses them ("two steps").
    """
    known = " ".join(s if isinstance(s, str) else json.dumps(sanitize(s), default=str) for s in sources)
    known_numbers = {n.replace(",", "") for n in re.findall(r"\d+(?:\.\d+)?", known)}
    unsupported = [item for item in IDENTIFIER.findall(text) if item.rstrip(".,:") not in known]
    remaining = re.sub(r"(?<=\d),(?=\d{3}\b)", "", IDENTIFIER.sub(" ", text))
    unsupported += [n for n in NUMBER.findall(remaining) if float(n) >= min_number and n not in known_numbers]
    return list(dict.fromkeys(unsupported))


# Checks never read stored data, so nobody knows whether it is sensitive.
ASSUMED_CONTENT = re.compile(
    r"(?i)\b(?:sensitive|confidential|personal|private|customer) (?:\w+ )?(?:data|information|files)\b"
)


def problems_in(text: str, sources: list[Any], min_number: int = 10) -> list[str]:
    """Reasons not to publish a model-written text. Empty means it passed."""
    problems = []
    if downplays(text):
        problems.append("It plays down a proven finding. State the risk instead.")
    if ASSUMED_CONTENT.search(text):
        problems.append("It is unknown what data the resource holds. Do not call it sensitive or similar.")
    if unknown := unsupported_facts(text, sources, min_number):
        problems.append(f"These values are not in the finding or guidance: {', '.join(unknown[:5])}.")
    return problems
