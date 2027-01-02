"""Writes and verifies the explanation of one finding."""

import json
from typing import Literal

from pydantic import BaseModel, Field

from app.agents import prompts
from app.checks.catalog import CHECKS
from app.domain import Finding
from app.llm.base import LLMError, strict_schema
from app.llm.client import LLMClient
from app.rag.citations import CitableGuidance, Citation
from app.security.untrusted import clean_model_text, sanitize, untrusted_block, without_instructions
from app.security.verification import problems_in


class ExplanationDraft(BaseModel):
    risk: str = Field(min_length=30, max_length=1200, description="two or three sentences")
    advice: str = Field(min_length=20, max_length=1200, description="one or two sentences")
    citations: list[str] = Field(max_length=8, description="list of guidance IDs")


class CriticVerdict(BaseModel):
    """Ollama writes keys in alphabetical order, so the reason comes before the verdict on purpose."""

    issue: str = Field(max_length=500, description='one short sentence, or "none"')
    publishable: bool = Field(description="true or false")


class Explanation(BaseModel):
    risk: str
    advice: str
    citations: list[Citation]
    source: Literal["llm", "template"]
    problems: list[str] = Field(default_factory=list)


def finding_facts(finding: Finding, fix_status: str = "") -> dict:
    """What a model may know about a finding. Never includes unmasked values."""
    return sanitize(
        {
            "problem": finding.title,
            "severity": finding.severity.value,
            "resource": finding.resource_id,
            "region": finding.region,
            "evidence": without_instructions(finding.evidence),
            "context": without_instructions(finding.context),
            "planned_fix": finding.action.summary
            if finding.action
            else "manual: " + " ".join(finding.manual_steps),
            "effect_of_fix": finding.action.impact if finding.action else "",
            **({"fix_status": fix_status} if fix_status else {}),
        }
    )


def template_explanation(finding: Finding, guidance: CitableGuidance) -> Explanation:
    """Text written by code, used whenever a model cannot provide verified text."""
    if finding.action:
        advice = f"{finding.action.summary}. {finding.action.impact}"
    else:
        advice = " ".join(finding.manual_steps)
    return Explanation(
        risk=CHECKS[finding.check_id].risk,
        advice=advice,
        citations=guidance.first_sentences(),
        source="template",
    )


def write_explanation(
    llm: LLMClient, finding: Finding, guidance: CitableGuidance, feedback: list[str]
) -> Explanation:
    """Ask the model for an explanation. Raises LLMError when it cannot provide one."""
    schema = strict_schema(ExplanationDraft)
    if guidance.ids:
        # The model can only pick IDs that exist, on every provider that enforces the schema.
        schema["properties"]["citations"]["items"]["enum"] = guidance.ids
    prompt = f"{guidance.prompt()}\n\nFinding:\n{untrusted_block('finding', finding_facts(finding))}"
    if feedback:
        prompt += "\n\nYour previous answer was rejected. Fix this: " + " ".join(feedback)
    draft = llm.structured("explain", prompts.EXPLAINER, prompt, ExplanationDraft, schema)
    citations, unknown = guidance.resolve(draft.citations)
    explanation = Explanation(
        risk=clean_model_text(draft.risk),
        advice=clean_model_text(draft.advice),
        citations=citations,
        source="llm",
    )
    if unknown:
        explanation.problems.append(f"These guidance IDs do not exist: {', '.join(unknown[:5])}.")
    return explanation


def verify_explanation(
    llm: LLMClient, finding: Finding, guidance: CitableGuidance, explanation: Explanation, use_llm: bool
) -> list[str]:
    """Problems that must be fixed before publishing. Code decides first, then the LLM critic."""
    text = f"{explanation.risk} {explanation.advice}"
    facts = finding_facts(finding)
    problems = list(explanation.problems)
    if not explanation.citations:
        problems.append("Cite at least one guidance sentence that supports the text.")
    problems += problems_in(text, [facts, guidance.prompt(), finding.cis or ""])
    if problems or not use_llm:
        return problems
    quotes = "\n".join(f"- {citation.quote}" for citation in explanation.citations)
    prompt = (
        f"Finding:\n{untrusted_block('finding', facts)}\n\nQuoted guidance:\n{quotes}\n\n"
        f"Explanation to check:\n{json.dumps({'risk': explanation.risk, 'advice': explanation.advice})}"
    )
    try:
        verdict = llm.structured("critic", prompts.CRITIC, prompt, CriticVerdict)
    except LLMError:
        # Checks in code are enough for facts that code wrote. Free text from the account, such as tags, can
        # mislead a model in ways no pattern catches, so then a second opinion is required.
        return (
            ["The reviewer was unavailable, and this finding has free text from AWS."]
            if finding.context
            else []
        )
    if verdict.publishable:
        return []
    return [clean_model_text(verdict.issue, limit=300) or "The reviewer rejected the text."]
