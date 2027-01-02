"""The audit workflow.

    planner -> specialists (parallel) -> triage -> grounding <-> critic -> report -> approval
                                                                                       |
                                                              rescan <- remediate <----+

State holds plain JSON values only, so every step can be saved to PostgreSQL and resumed after a crash.
"""

import operator
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol, TypedDict

import structlog
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send, interrupt
from pydantic import BaseModel, Field

from app.agents import prompts
from app.agents.explain import Explanation, template_explanation, verify_explanation, write_explanation
from app.agents.report import (
    NOT_REQUESTED,
    SKIPPED_BY_PLANNER,
    gap_note,
    summary_facts,
    template_summary,
    totals,
)
from app.checks.catalog import CHECKS, was_assessed
from app.checks.runner import not_assessed, run_domain
from app.config import Settings
from app.domain import Coverage, Domain, Finding
from app.llm.base import LLMError
from app.llm.client import LLMClient
from app.rag.citations import CitableGuidance
from app.rag.search import GuidanceSearch
from app.security.untrusted import (
    clean_model_text,
    clean_text,
    looks_like_injection,
    untrusted_block,
    without_instructions,
)
from app.security.verification import problems_in, states_counts
from app.tools.aws import AwsReadError, AwsSession
from app.tools.context import Toolbox

log = structlog.get_logger()

INVESTIGATED_PER_DOMAIN = 3


@dataclass
class History:
    """What earlier audits and people already decided about this account."""

    previous: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Problems still open after earlier audits: fingerprint to check ID and region."""
    accepted: dict[str, str] = field(default_factory=dict)
    """Accepted risks: fingerprint to reason."""


@dataclass
class AuditResults:
    findings: list[Finding]
    explanations: dict[str, Explanation]
    statuses: dict[str, str]
    coverage: list[Coverage]
    resolved: list[str]
    summary: str


class Store(Protocol):
    """Where the workflow reads history and writes progress. Implemented by the database layer."""

    def emit(self, kind: str, message: str, **data: Any) -> None: ...

    def history(self) -> History: ...

    def save_results(self, results: AuditResults) -> int:
        """Save the results and return how many fixes need approval."""
        ...


class Remediator(Protocol):
    """Runs approved fixes. Only the remediation worker provides one."""

    def execute(self) -> None: ...

    def confirm(self) -> None: ...


@dataclass
class AuditDeps:
    settings: Settings
    store: Store
    llm: LLMClient
    search: Callable[[], GuidanceSearch]
    session: Callable[[], AwsSession]
    remediator: Remediator | None = None


class AuditState(TypedDict, total=False):
    audit_id: str
    regions: list[str]
    requested_domains: list[str]
    objective: str
    domains: list[str]
    findings: Annotated[list[dict], operator.add]
    coverage: Annotated[list[dict], operator.add]
    ranked: list[dict]
    statuses: dict[str, str]
    resolved: list[str]
    explanations: dict[str, dict]
    pending: list[str]
    feedback: dict[str, list[str]]
    revision: int
    fixes: int


class SpecialistInput(TypedDict):
    domain: str
    regions: list[str]


class Plan(BaseModel):
    areas: list[Domain] = Field(description="list of area names")
    reason: str = Field(max_length=500, description="one short sentence")


class Summary(BaseModel):
    summary: str = Field(min_length=40, max_length=1200, description="two to four sentences")


class AuditAgents:
    def __init__(self, deps: AuditDeps) -> None:
        self.deps = deps
        self._guidance: dict[str, CitableGuidance] = {}

    # --- Planner ---

    def planner(self, state: AuditState) -> AuditState:
        """Pick the domains. Without a stated goal everything requested is inspected, and no LLM is asked."""
        requested = [Domain(d) for d in state["requested_domains"]]
        chosen, reason = requested, "All requested areas"
        objective = clean_text(state.get("objective", ""), limit=500)
        if objective and len(requested) > 1 and self.deps.llm.available:
            prompt = f"Goal:\n{untrusted_block('goal', objective)}\n\nAvailable areas: {', '.join(requested)}"
            try:
                plan = self.deps.llm.structured("plan", prompts.PLANNER, prompt, Plan)
                picked = [d for d in requested if d in plan.areas]
                if picked:
                    chosen, reason = picked, clean_model_text(plan.reason, limit=300)
            except LLMError:
                reason = "All requested areas, because the planner was unavailable"
        skipped = [c for d in requested if d not in chosen for c in not_assessed(d, SKIPPED_BY_PLANNER)]
        outside = [c for d in Domain if d not in requested for c in not_assessed(d, NOT_REQUESTED)]
        self.deps.store.emit(
            "planned", f"Inspecting {', '.join(chosen)}", domains=[d.value for d in chosen], reason=reason
        )
        return {
            "domains": [d.value for d in chosen],
            "coverage": [c.model_dump(mode="json") for c in skipped + outside],
        }

    @staticmethod
    def fan_out(state: AuditState) -> list[Send]:
        return [
            Send("specialist", SpecialistInput(domain=d, regions=state["regions"])) for d in state["domains"]
        ]

    # --- Specialists ---

    def specialist(self, task: SpecialistInput) -> AuditState:
        """Run the checks of one domain, then let the model look for useful context."""
        domain = Domain(task["domain"])
        name = domain.value
        self.deps.store.emit("specialist_started", f"Inspecting {name}", domain=name)
        try:
            session = self.deps.session()
            result = run_domain(session, domain, task["regions"], self.deps.settings)
        except AwsReadError as exc:
            # Without credentials nothing can be read. That is a gap in the report, not a clean result.
            coverage = not_assessed(domain, str(exc))
            self.deps.store.emit("specialist_failed", f"Could not inspect {name}: {exc}", domain=name)
            return {"findings": [], "coverage": [c.model_dump(mode="json") for c in coverage]}
        self._investigate(session, domain, result.findings)
        if suspicious := [
            f.resource_id for f in result.findings if looks_like_injection([f.evidence, f.context])
        ]:
            self.deps.store.emit(
                "injection_suspected",
                "AWS data contains text that looks like instructions to an AI. It was treated as data.",
                resources=[clean_text(r) for r in suspicious],
            )
        self.deps.store.emit(
            "specialist_finished",
            f"{name}: {len(result.findings)} findings",
            domain=name,
            findings=len(result.findings),
        )
        return {
            "findings": [f.model_dump(mode="json") for f in result.findings],
            "coverage": [c.model_dump(mode="json") for c in result.coverage],
        }

    def _investigate(self, session: AwsSession, domain: Domain, findings: list[Finding]) -> None:
        limit = self.deps.settings.llm_max_tool_calls
        if not findings or not limit or not self.deps.llm.available:
            return
        worst = sorted(findings, key=lambda f: -f.risk_score)[:INVESTIGATED_PER_DOMAIN]
        toolbox = Toolbox(session, domain, worst)
        listing = {
            key: {"problem": f.title, "resource": f.resource_id, "evidence": without_instructions(f.evidence)}
            for key, f in toolbox.findings.items()
        }
        prompt = f"Findings:\n{untrusted_block('findings', listing)}"
        try:
            runs = self.deps.llm.use_tools(
                "investigate", prompts.INVESTIGATOR, prompt, toolbox.specs(), toolbox.run, limit
            )
        except LLMError:
            return
        names = [run.call.name for run in runs]
        self.deps.store.emit(
            "investigated", f"{domain.value}: used {len(runs)} tools", domain=domain.value, tools=names
        )

    # --- Triage ---

    def triage(self, state: AuditState) -> AuditState:
        """Rank findings by risk and compare them with earlier audits and accepted risks."""
        findings = [Finding.model_validate(f) for f in state.get("findings", [])]
        findings.sort(key=lambda f: (-f.risk_score, f.check_id, f.resource_arn))
        history = self.deps.store.history()
        statuses = {}
        for finding in findings:
            key = finding.fingerprint
            if key in history.accepted:
                statuses[key] = "accepted"
            else:
                statuses[key] = "recurring" if key in history.previous else "new"
        # A problem is resolved only if this audit completely checked the place where it was.
        coverage = [Coverage.model_validate(c) for c in state.get("coverage", [])]
        resolved = [
            key
            for key, (check_id, region) in history.previous.items()
            if key not in statuses and was_assessed(check_id, region, coverage, state["regions"])
        ]
        open_keys = [f.fingerprint for f in findings if statuses[f.fingerprint] != "accepted"]
        explained = open_keys[: self.deps.settings.llm_max_explained_findings]
        explanations = {
            f.fingerprint: template_explanation(f, self._guidance_for(f.check_id)).model_dump(mode="json")
            for f in findings
        }
        return {
            "ranked": [f.model_dump(mode="json") for f in findings],
            "statuses": statuses,
            "resolved": resolved,
            "explanations": explanations,
            "pending": explained if self.deps.llm.available else [],
            "feedback": {},
            "revision": 0,
        }

    def _guidance_for(self, check_id: str) -> CitableGuidance:
        """Guidance is the same for every finding of a check, so it is searched once."""
        if check_id not in self._guidance:
            query = CHECKS[check_id].guidance_query
            chunks = self.deps.search().search(query, self.deps.settings.rag_top_k, check_id)
            self._guidance[check_id] = CitableGuidance(chunks)
        return self._guidance[check_id]

    # --- Grounding and critic ---

    def _pending_findings(self, state: AuditState) -> list[Finding]:
        pending = set(state["pending"])
        return [f for f in map(Finding.model_validate, state["ranked"]) if f.fingerprint in pending]

    def _in_parallel[T](self, work: Callable[[Finding], T], findings: list[Finding]) -> list[T]:
        with ThreadPoolExecutor(max_workers=self.deps.settings.llm_concurrency) as pool:
            return list(pool.map(work, findings))

    def grounding(self, state: AuditState) -> AuditState:
        """Write an explanation with citations for each pending finding."""
        findings = self._pending_findings(state)
        self.deps.store.emit("grounding", f"Explaining {len(findings)} findings", revision=state["revision"])

        def write(finding: Finding) -> Explanation | None:
            guidance = self._guidance_for(finding.check_id)
            try:
                feedback = state["feedback"].get(finding.fingerprint, [])
                return write_explanation(self.deps.llm, finding, guidance, feedback)
            except LLMError:
                return None

        explanations = dict(state["explanations"])
        pending = []
        for finding, explanation in zip(findings, self._in_parallel(write, findings), strict=True):
            if explanation is None:
                explanation = template_explanation(finding, self._guidance_for(finding.check_id))
            else:
                pending.append(finding.fingerprint)
            explanations[finding.fingerprint] = explanation.model_dump(mode="json")
        return {"explanations": explanations, "pending": pending}

    def critic(self, state: AuditState) -> AuditState:
        """Verify new explanations. Text that still fails at the end is replaced by a template."""
        findings = self._pending_findings(state)
        explanations = dict(state["explanations"])

        def review(finding: Finding) -> list[str]:
            return verify_explanation(
                self.deps.llm,
                finding,
                self._guidance_for(finding.check_id),
                Explanation.model_validate(explanations[finding.fingerprint]),
                self.deps.settings.llm_critic_enabled,
            )

        feedback = {
            finding.fingerprint: problems
            for finding, problems in zip(findings, self._in_parallel(review, findings), strict=True)
            if problems
        }
        revision = state["revision"] + 1
        final = revision > self.deps.settings.max_revisions
        if final:
            for finding in findings:
                if finding.fingerprint in feedback:
                    fallback = template_explanation(finding, self._guidance_for(finding.check_id))
                    explanations[finding.fingerprint] = fallback.model_dump(mode="json")
        if findings:
            self.deps.store.emit(
                "reviewed",
                f"Accepted {len(findings) - len(feedback)} of {len(findings)} explanations",
                rejected=len(feedback),
                replaced=len(feedback) if final else 0,
                problems=sorted({problem for problems in feedback.values() for problem in problems})[:10],
            )
        return {
            "explanations": explanations,
            "pending": [] if final else list(feedback),
            "feedback": feedback,
            "revision": revision,
        }

    @staticmethod
    def after_critic(state: AuditState) -> str:
        return "grounding" if state["pending"] else "report"

    # --- Report ---

    def report(self, state: AuditState) -> AuditState:
        findings = [Finding.model_validate(f) for f in state["ranked"]]
        coverage = [Coverage.model_validate(c) for c in state.get("coverage", [])]
        facts = summary_facts(findings, state["statuses"], coverage, state["resolved"])
        results = AuditResults(
            findings=findings,
            explanations={k: Explanation.model_validate(e) for k, e in state["explanations"].items()},
            statuses=state["statuses"],
            coverage=coverage,
            resolved=state["resolved"],
            summary=self._write_summary(facts),
        )
        fixes = self.deps.store.save_results(results)
        return {"fixes": fixes}

    def _write_summary(self, facts: dict[str, Any]) -> str:
        """Code writes the totals and the gaps. The model adds what they mean and what to do first."""
        fallback = template_summary(facts)
        if not facts["open_findings"] or not self.deps.llm.available:
            return fallback
        known = {key: facts[key] for key in ("most_important", "highest_severity")}
        try:
            prompt = f"Facts:\n{untrusted_block('facts', known)}"
            answer = self.deps.llm.structured("summary", prompts.SUMMARY, prompt, Summary)
        except LLMError:
            return fallback
        text = clean_model_text(answer.summary)
        if states_counts(text) or problems_in(text, [known]):
            return fallback
        return f"{totals(facts)} {text}{gap_note(facts)}"

    # --- Approval and remediation ---

    @staticmethod
    def after_report(state: AuditState) -> str:
        return "approval" if state["fixes"] else END

    def approval(self, state: AuditState) -> AuditState:
        """Stop here until a person decides. The decision itself is always read from the database."""
        interrupt({"fixes": state["fixes"]})
        return {}

    def remediate(self, state: AuditState) -> AuditState:
        if self.deps.remediator is None:
            raise RuntimeError("This worker is not allowed to change anything in AWS")
        self.deps.remediator.execute()
        return {}

    def rescan(self, state: AuditState) -> AuditState:
        if self.deps.remediator is None:
            raise RuntimeError("This worker is not allowed to change anything in AWS")
        self.deps.remediator.confirm()
        return {}


def build_graph(deps: AuditDeps, checkpointer: BaseCheckpointSaver | None) -> CompiledStateGraph:
    agents = AuditAgents(deps)
    graph = StateGraph(AuditState)
    graph.add_node("planner", agents.planner)
    graph.add_node("specialist", agents.specialist, input_schema=SpecialistInput)  # type: ignore[arg-type]
    graph.add_node("triage", agents.triage)
    graph.add_node("grounding", agents.grounding)
    graph.add_node("critic", agents.critic)
    graph.add_node("report", agents.report)
    graph.add_node("approval", agents.approval)
    graph.add_node("remediate", agents.remediate)
    graph.add_node("rescan", agents.rescan)

    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", agents.fan_out, ["specialist"])
    graph.add_edge("specialist", "triage")
    graph.add_conditional_edges("triage", agents.after_critic, ["grounding", "report"])
    graph.add_edge("grounding", "critic")
    graph.add_conditional_edges("critic", agents.after_critic, ["grounding", "report"])
    graph.add_conditional_edges("report", agents.after_report, ["approval", END])
    graph.add_edge("approval", "remediate")
    graph.add_edge("remediate", "rescan")
    graph.add_edge("rescan", END)
    return graph.compile(checkpointer=checkpointer)
