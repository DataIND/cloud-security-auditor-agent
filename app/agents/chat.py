"""Answers questions about a finished audit, using only its findings and the guidance."""

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from app.agents import prompts
from app.agents.explain import finding_facts
from app.domain import Finding
from app.llm.base import LLMError, strict_schema
from app.llm.client import LLMClient
from app.rag.citations import CitableGuidance, Citation
from app.rag.search import GuidanceSearch, tokenize
from app.security.untrusted import clean_model_text, clean_text, untrusted_block
from app.security.verification import problems_in

MAX_FINDINGS = 12
NO_ANSWER = (
    "I cannot answer that from this audit and its guidance. Try asking about a specific finding, its risk, "
    "or how to fix it."
)
UNAVAILABLE = "The assistant is unavailable right now. The findings and the report are still complete."


class PassageGrades(BaseModel):
    relevant: list[str] = Field(description="list of passage IDs, possibly empty")


class ChatDraft(BaseModel):
    answerable: bool = Field(description="true or false")
    answer: str = Field(max_length=2000, description="text, or empty if not answerable")
    findings: list[str] = Field(max_length=MAX_FINDINGS, description="list of finding IDs")
    citations: list[str] = Field(max_length=8, description="list of guidance IDs")


@dataclass
class ChatAnswer:
    answer: str
    answered: bool
    finding_keys: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)


def grade_guidance(
    llm: LLMClient, question: str, guidance: CitableGuidance, use_llm: bool
) -> CitableGuidance:
    """Keep only passages that help with the question. Falls back to shared words without an LLM."""
    chunks = {f"G{i}": chunk for i, chunk in enumerate(guidance.chunks, start=1)}
    if not chunks:
        return guidance
    if use_llm and llm.available:
        schema = strict_schema(PassageGrades)
        schema["properties"]["relevant"]["items"]["enum"] = list(chunks)
        passages = "\n".join(f"[{key}] {chunk.search_text}" for key, chunk in chunks.items())
        prompt = f"Passages:\n{passages}\n\nQuestion:\n{untrusted_block('question', question)}"
        try:
            grades = llm.structured("grade", prompts.GRADER, prompt, PassageGrades, schema)
            return CitableGuidance([chunk for key, chunk in chunks.items() if key in grades.relevant])
        except LLMError:
            pass
    words = set(tokenize(question))
    return CitableGuidance([c for c in chunks.values() if len(words & set(tokenize(c.search_text))) >= 2])


def answer_question(
    llm: LLMClient,
    search: GuidanceSearch,
    question: str,
    summary: str,
    findings: list[Finding],
    fix_statuses: dict[str, str],
    history: list[tuple[str, str]],
    top_k: int,
    llm_grading: bool,
) -> ChatAnswer:
    """``findings`` must be ordered by risk. ``fix_statuses`` and the returned keys use fingerprints."""
    if not llm.available:
        return ChatAnswer(UNAVAILABLE, answered=False)
    question = clean_text(question, limit=1000)
    guidance = grade_guidance(llm, question, CitableGuidance(search.search(question, top_k)), llm_grading)
    shown = {f"F{i}": finding for i, finding in enumerate(findings[:MAX_FINDINGS], start=1)}

    schema = strict_schema(ChatDraft)
    for name, allowed in (("findings", list(shown)), ("citations", guidance.ids)):
        if allowed:
            schema["properties"][name]["items"]["enum"] = allowed
    facts = {
        key: finding_facts(finding, fix_statuses.get(finding.fingerprint, ""))
        for key, finding in shown.items()
    }
    audit = {"summary": summary, "total_findings": len(findings), "findings_shown": len(shown)}
    earlier = [{"question": q, "answer": a} for q, a in history[-3:]]
    parts = [
        f"Audit:\n{untrusted_block('audit', audit)}",
        f"Findings:\n{untrusted_block('findings', facts)}",
        guidance.prompt() if guidance.ids else "No guidance matches this question.",
    ]
    if earlier:
        parts.append(f"Earlier conversation:\n{untrusted_block('conversation', earlier)}")
    parts.append(f"Question:\n{untrusted_block('question', question)}")
    sources = [facts, audit, guidance.prompt()]
    for _ in range(2):
        try:
            draft = llm.structured("chat", prompts.CHAT, "\n\n".join(parts), ChatDraft, schema)
        except LLMError:
            return ChatAnswer(UNAVAILABLE, answered=False)
        # Readers never see these IDs, so a reference such as "(F1 and G2.1)" means nothing to them.
        text = re.sub(r"\s*\((?:[FG]\d+(?:\.\d+)?(?:,? and |, )?)+\)", "", clean_model_text(draft.answer))
        citations, _ = guidance.resolve(draft.citations)
        used = [shown[key].fingerprint for key in dict.fromkeys(draft.findings) if key in shown]
        if not draft.answerable or not text or not (citations or used):
            break
        problems = problems_in(text, sources)
        if not problems:
            return ChatAnswer(text, True, used, citations)
        parts.append("Your previous answer was rejected. Fix this: " + " ".join(problems))
    return ChatAnswer(NO_ANSWER, answered=False)
