"""A scripted model for tests."""

import json
from collections.abc import Callable

from app.llm.base import Reply, Request, ToolCall, Usage

Answer = dict | str | Exception | list[ToolCall]


class ScriptedModel:
    """Answers each task with a fixed value, or with the result of a function of the request."""

    name = "scripted"
    output_headroom = 0

    def __init__(self, **answers: Answer | Callable[[Request], Answer]) -> None:
        self.answers = {
            "Plan": {"reason": "All areas matter", "areas": ["s3", "network", "iam", "logging"]},
            "ExplanationDraft": {
                "risk": "Attackers on the internet could reach this resource and misuse it.",
                "advice": "Apply the planned fix after checking who depends on it.",
                "citations": ["G1.1"],
            },
            "CriticVerdict": {"issue": "none", "publishable": True},
            "Summary": {"summary": "The account has serious problems. Fix the public storage buckets first."},
            "tools": [],
        } | answers
        self.requests: list[Request] = []

    def complete(self, request: Request) -> Reply:
        self.requests.append(request)
        answer = self.answers["tools" if request.tools else request.schema_name]
        if callable(answer):
            answer = answer(request)
        if isinstance(answer, Exception):
            raise answer
        usage = Usage(100, 50)
        if isinstance(answer, list):
            return Reply("", usage, tuple(answer))
        return Reply(answer if isinstance(answer, str) else json.dumps(answer), usage)

    def count(self, schema_name: str) -> int:
        return sum(1 for r in self.requests if r.schema_name == schema_name and not r.tools)
