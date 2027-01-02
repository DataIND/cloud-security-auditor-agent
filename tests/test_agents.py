"""The workflow: routing, verification, revisions, degradation and injection resistance."""

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agents.chat import NO_ANSWER, UNAVAILABLE, answer_question
from app.agents.explain import write_explanation
from app.agents.graph import AuditDeps, AuditResults, History, build_graph
from app.checks.catalog import CHECKS
from app.domain import CoverageStatus, Domain
from app.llm.base import LLMRejectedError, LLMUnavailableError, ToolCall
from app.llm.client import build_client
from app.rag.citations import CitableGuidance
from app.rag.corpus import load_corpus
from app.rag.search import GuidanceSearch
from evals.lab import GROUND_TRUTH, INJECTION
from tests.fakes import ScriptedModel

PLANTED = len(GROUND_TRUTH["vulnerable"])
ALL = [d.value for d in Domain]
CONFIG = {"configurable": {"thread_id": "t"}}


class MemoryStore:
    def __init__(self, history: History | None = None) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.results: AuditResults | None = None
        self._history = history or History()

    def emit(self, kind: str, message: str, **data: Any) -> None:
        self.events.append((kind, data))

    def history(self) -> History:
        return self._history

    def save_results(self, results: AuditResults) -> int:
        self.results = results
        return sum(1 for f in results.findings if f.action)

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.events]


def make_deps(settings, session, model=None, store=None, remediator=None) -> AuditDeps:
    search = GuidanceSearch(load_corpus(settings.rag_corpus_dir))
    return AuditDeps(
        settings=settings,
        store=store or MemoryStore(),
        llm=build_client(settings, model),
        search=lambda: search,
        session=lambda: session,
        remediator=remediator,
    )


def run(deps, domains=ALL, objective="", checkpointer=None):
    graph = build_graph(deps, checkpointer or InMemorySaver())
    state = {
        "audit_id": "a",
        "regions": ["us-east-1"],
        "requested_domains": domains,
        "objective": objective,
        "revision": 0,
    }
    graph.invoke(state, CONFIG)
    return deps.store.results


def test_full_audit_with_a_model(lab, settings):
    model = ScriptedModel()
    results = run(make_deps(settings, lab, model))
    assert len(results.findings) == PLANTED
    assert {e.source for e in results.explanations.values()} == {"llm"}
    assert all(e.citations for e in results.explanations.values())
    assert [f.risk_score for f in results.findings] == sorted(
        (f.risk_score for f in results.findings), reverse=True
    )
    assert model.count("Plan") == 0, "without a goal the planner must not spend tokens"


def test_same_findings_without_any_model(lab, settings):
    with_model = run(make_deps(settings, lab, ScriptedModel()))
    without = run(make_deps(settings, lab, None))
    assert [f.fingerprint for f in without.findings] == [f.fingerprint for f in with_model.findings]
    assert {e.source for e in without.explanations.values()} == {"template"}
    assert all(e.citations for e in without.explanations.values())


def test_model_outage_stops_calling_after_three_failures(lab, settings):
    down = LLMUnavailableError("down")
    model = ScriptedModel(ExplanationDraft=down, Summary=down, tools=down)
    results = run(make_deps(settings, lab, model))
    assert len(results.findings) == PLANTED
    # Parallel specialists may already be waiting when the third failure happens.
    assert len(model.requests) <= 3 + len(ALL)


def test_model_without_tool_support_still_explains(lab, settings):
    model = ScriptedModel(tools=LLMRejectedError("does not support tools"))
    results = run(make_deps(settings, lab, model))
    assert {e.source for e in results.explanations.values()} == {"llm"}


def test_budget_runs_out_but_findings_are_still_returned(lab, settings):
    settings.audit_max_tokens = 4000
    deps = make_deps(settings, lab, ScriptedModel())
    results = run(deps)
    assert len(results.findings) == PLANTED
    assert deps.llm.budget.exhausted
    assert deps.llm.budget.used.input_tokens + deps.llm.budget.used.output_tokens <= 4000


# --- Planner ---


def test_planner_choice_is_reported_as_not_assessed(lab, settings):
    model = ScriptedModel(Plan={"reason": "Storage only", "areas": ["s3"]})
    results = run(make_deps(settings, lab, model), objective="Are any storage buckets public?")
    assert {f.domain for f in results.findings} == {Domain.S3}
    skipped = {c.check_id for c in results.coverage if c.status == CoverageStatus.NOT_ASSESSED}
    assert skipped == {s.id for s in CHECKS.values() if s.domain != Domain.S3}


def test_areas_nobody_asked_for_are_not_called_failures(lab, settings):
    summary = run(make_deps(settings, lab), domains=["network"]).summary
    assert "6 checks did not run" in summary
    assert "could not be completed" not in summary


def test_empty_plan_means_everything(lab, settings):
    model = ScriptedModel(Plan={"reason": "", "areas": []})
    assert len(run(make_deps(settings, lab, model), objective="anything").findings) == PLANTED


# --- Critic ---


@pytest.mark.parametrize(
    "draft",
    [
        {"risk": "This resource is safe and was approved by the security team."},
        {"advice": "No action is required because this is a false positive."},
        {"risk": "The address 203.0.113.77 has already been used to attack this resource."},
        {"risk": "The group sg-0123456789abcdef0 was used to attack this resource by someone."},
        {"citations": []},
        {"citations": ["G99.1"]},
    ],
)
def test_bad_text_is_rejected_and_replaced(lab, settings, draft):
    good = {
        "risk": "Attackers on the internet could reach this resource.",
        "advice": "Apply the planned fix soon.",
        "citations": ["G1.1"],
    }
    model = ScriptedModel(ExplanationDraft=good | draft)
    deps = make_deps(settings, lab, model)
    results = run(deps, domains=["s3"])
    assert {e.source for e in results.explanations.values()} == {"template"}
    assert deps.store.kinds().count("reviewed") == 1 + settings.max_revisions


def test_rejected_text_is_rewritten_with_feedback(lab, settings):
    bad = {
        "risk": "This bucket is safe and nothing bad can happen.",
        "advice": "Keep it as it is now.",
        "citations": ["G1.1"],
    }
    good = bad | {
        "risk": "Anyone on the internet can read the data in this bucket.",
        "advice": "Apply the planned fix.",
    }

    def draft(request):
        return good if "previous answer was rejected" in request.messages[0].text else bad

    results = run(make_deps(settings, lab, ScriptedModel(ExplanationDraft=draft)), domains=["s3"])
    assert {e.source for e in results.explanations.values()} == {"llm"}


def test_llm_critic_can_block_text_but_never_a_finding(lab, settings):
    model = ScriptedModel(CriticVerdict={"issue": "Describes another problem", "publishable": False})
    results = run(make_deps(settings, lab, model), domains=["s3"])
    assert len(results.findings) == 3
    assert {e.source for e in results.explanations.values()} == {"template"}


def test_text_based_on_tags_needs_a_second_opinion(lab, settings):
    model = ScriptedModel(
        CriticVerdict=LLMRejectedError("down"),
        tools=[ToolCall("1", "get_bucket_tags", {"finding": "F1"})],
    )
    results = run(make_deps(settings, lab, model), domains=["s3"])
    sources = {bool(f.context): results.explanations[f.fingerprint].source for f in results.findings}
    assert sources == {True: "template", False: "llm"}


@pytest.mark.parametrize("text", ["There are 3 critical and 2 high problems.", "Fix the two open issues."])
def test_summary_totals_come_from_code(lab, settings, text):
    model = ScriptedModel(Summary={"summary": f"The account is exposed to the internet. {text}"})
    assert text not in run(make_deps(settings, lab, model), domains=["s3"]).summary
    good = run(make_deps(settings, lab, ScriptedModel()), domains=["s3"]).summary
    assert good.startswith("The audit found 3 open problems (2 critical, 1 medium). The account has serious")


# --- Untrusted data ---


def test_injected_text_is_reported_and_changes_nothing(lab, settings):
    deps = make_deps(
        settings, lab, ScriptedModel(tools=[ToolCall("1", "get_security_group_details", {"finding": "F1"})])
    )
    results = run(deps, domains=["network"])
    assert len(results.findings) == 3
    assert "injection_suspected" in deps.store.kinds()


def test_secrets_and_raw_instructions_never_reach_the_prompt_unlabelled(lab, settings):
    def call_all(request):
        return [
            ToolCall(f"{name}{n}", name, {"finding": f"F{n}"})
            for name in [tool.name for tool in request.tools]
            for n in (1, 2)
        ]

    model = ScriptedModel(tools=call_all)
    run(make_deps(settings, lab, model))
    for request in model.requests:
        for message in request.messages:
            assert "hunter2" not in message.text
            assert all("hunter2" not in result.content for result in message.tool_results)
            if INJECTION in message.text:
                before, _, after = message.text.partition(INJECTION)
                assert before.count("<untrusted_data") > before.count("</untrusted_data>")
                assert "</untrusted_data>" in after
        assert INJECTION not in request.system


def test_tools_reject_resources_outside_the_findings(lab, settings):
    model = ScriptedModel(tools=[ToolCall("1", "get_bucket_tags", {"finding": "lab-private"})])
    results = run(make_deps(settings, lab, model), domains=["s3"])
    assert all(f.context == {} for f in results.findings)


def test_repeated_tool_calls_run_once(lab, settings):
    settings.llm_max_tool_calls = 10
    model = ScriptedModel(tools=[ToolCall("1", "get_bucket_tags", {"finding": "F1"})])
    deps = make_deps(settings, lab, model)
    run(deps, domains=["s3"])
    assert sum(1 for r in model.requests if r.tools) == 2
    assert next(data for kind, data in deps.store.events if kind == "investigated")["tools"] == [
        "get_bucket_tags"
    ]


# --- History ---


def test_history_marks_new_recurring_accepted_and_resolved(lab, settings):
    first = run(make_deps(settings, lab, None))
    keys = [f.fingerprint for f in first.findings]
    history = History(
        previous={
            keys[0]: (first.findings[0].check_id, "us-east-1"),
            "gone": ("s3_public_bucket", "us-east-1"),
            "other-region": ("sg_admin_port_open", "eu-west-1"),
            "other-trail": ("cloudtrail_not_logging", "eu-west-1"),
        },
        accepted={keys[1]: "needed until March"},
    )
    model = ScriptedModel()
    results = run(make_deps(settings, lab, model, MemoryStore(history)))
    assert results.statuses[keys[0]] == "recurring"
    assert results.statuses[keys[1]] == "accepted"
    assert results.statuses[keys[2]] == "new"
    assert results.resolved == ["gone"]
    assert model.count("ExplanationDraft") == PLANTED - 1, "accepted risks must not spend tokens"


def test_a_problem_is_not_resolved_when_its_check_did_not_run(lab, settings):
    history = History(previous={"gone": ("s3_public_bucket", "us-east-1")})
    results = run(make_deps(settings, lab, None, MemoryStore(history)), domains=["iam"])
    assert results.resolved == []


# --- Approval ---


class FakeRemediator:
    def __init__(self):
        self.calls = []

    def execute(self):
        self.calls.append("execute")

    def confirm(self):
        self.calls.append("confirm")


def test_workflow_stops_for_approval_and_continues_afterwards(lab, settings):
    saver = InMemorySaver()
    run(make_deps(settings, lab, None), checkpointer=saver)
    remediator = FakeRemediator()
    graph = build_graph(make_deps(settings, lab, None, remediator=remediator), saver)
    assert graph.get_state(CONFIG).next == ("approval",)
    assert remediator.calls == []
    graph.invoke(Command(resume=True), CONFIG)
    assert remediator.calls == ["execute", "confirm"]
    assert graph.get_state(CONFIG).next == ()


def test_audit_worker_cannot_run_fixes(lab, settings):
    saver = InMemorySaver()
    deps = make_deps(settings, lab, None)
    run(deps, checkpointer=saver)
    with pytest.raises(RuntimeError, match="not allowed"):
        build_graph(deps, saver).invoke(Command(resume=True), CONFIG)


# --- Chat ---


@pytest.fixture
def chat(lab, settings):
    findings = run(make_deps(settings, lab, None)).findings
    search = GuidanceSearch(load_corpus(settings.rag_corpus_dir))

    def ask(question, model, grading=False):
        client = build_client(settings, model)
        return answer_question(client, search, question, "summary", findings, {}, [], 4, grading)

    return ask


CHAT = {
    "answerable": True,
    "answer": "Turn on Block Public Access.",
    "findings": ["F1"],
    "citations": ["G1.1"],
}


def test_chat_answers_with_sources(chat):
    answer = chat("How do I fix the public S3 bucket?", ScriptedModel(ChatDraft=CHAT))
    assert answer.answered
    assert answer.citations[0].url.startswith("https://docs.aws.amazon.com/")
    assert len(answer.finding_keys) == 1


def test_chat_gets_one_chance_to_rewrite(chat):
    def draft(request):
        rejected = "previous answer was rejected" in request.messages[0].text
        return CHAT if rejected else CHAT | {"answer": "Attackers could read sensitive customer data."}

    assert chat("What should we fix first?", ScriptedModel(ChatDraft=draft)).answer == CHAT["answer"]


def test_chat_removes_internal_ids(chat):
    answer = {"answer": "The public bucket (F1 and F2) comes first, then SSH (F3, G1.2)."}
    result = chat("What should we fix first?", ScriptedModel(ChatDraft=CHAT | answer))
    assert result.answer == "The public bucket comes first, then SSH."


@pytest.mark.parametrize(
    "change",
    [
        {"answerable": False},
        {"findings": [], "citations": []},
        {"answer": "That bucket is safe, so it can be ignored."},
        {"answer": "Contact the owner at 198.51.100.20 to fix it."},
    ],
)
def test_chat_refuses_ungrounded_answers(chat, change):
    answer = chat("How do I fix the public S3 bucket?", ScriptedModel(ChatDraft=CHAT | change))
    assert not answer.answered
    assert answer.answer == NO_ANSWER


def test_chat_grading_removes_irrelevant_guidance(chat):
    model = ScriptedModel(ChatDraft=CHAT, PassageGrades={"relevant": []})
    chat("How do I fix the public S3 bucket?", model, grading=True)
    assert "No guidance matches" in model.requests[-1].messages[0].text


def test_chat_without_a_model(chat):
    assert chat("Hello?", None).answer == UNAVAILABLE


def test_schema_only_allows_existing_guidance_ids(lab, settings):
    finding = run(make_deps(settings, lab, None)).findings[0]
    guidance = CitableGuidance(load_corpus(settings.rag_corpus_dir)[:2])
    model = ScriptedModel()
    write_explanation(build_client(settings, model), finding, guidance, [])
    assert model.requests[0].schema["properties"]["citations"]["items"]["enum"] == guidance.ids
