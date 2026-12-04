"""LLM-as-judge over training data: both the LLM-labeled teacher data and the teacher-labeled student data pass
through here before they are written.

The judge sees exactly what the labeling model saw (the rendered QU prompt: task rules + CVR/taxonomy context + query)
plus the candidate answer, and returns a per-field Verdict. Which model judges is config (`models.judge`), so it is not
tied to any provider. A judge reply that cannot be parsed counts as a fail, never as a crash.
"""

from __future__ import annotations

import json
import logging
import re

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import BaseModel, ValidationError

from qu.config import PROJECT_ROOT, Settings
from qu.inference.model_runner import ModelRunner, build_runner
from qu.prompts import PromptBuilder
from qu.schemas import ChatMessage, QueryContext

log = logging.getLogger(__name__)

_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)


class Verdict(BaseModel):
    title_ok: bool = False
    expansions_ok: bool = False
    salary_ok: bool = False
    location_ok: bool = False
    other_ok: bool = False
    passed: bool = False
    reason: str = ""


def parse_verdict(raw: str) -> Verdict:
    m = _JSON_OBJ.search(raw or "")
    if not m:
        return Verdict(reason=f"judge reply has no JSON object: {raw[:200]!r}")
    try:
        v = Verdict.model_validate(json.loads(m.group(0)))
    except (json.JSONDecodeError, ValidationError) as e:
        return Verdict(reason=f"judge reply is not a valid verdict: {e.__class__.__name__}: {raw[:200]!r}")
    # passed requires every field to pass, whatever the judge said
    v.passed = v.passed and v.title_ok and v.expansions_ok and v.salary_ok and v.location_ok and v.other_ok
    return v


class LLMJudge:
    def __init__(self, s: Settings, runner: ModelRunner | None = None, builder: PromptBuilder | None = None):
        self.runner = runner or build_runner(s.models.judge)
        self.builder = builder or PromptBuilder(s)
        env = Environment(loader=FileSystemLoader(PROJECT_ROOT / s.prompts.dir), undefined=StrictUndefined)
        self.system = env.get_template(s.prompts.judge_system_template).render().strip()
        self.template = env.get_template(s.prompts.judge_template)

    def prompt(self, ctx: QueryContext, answer_ts: str) -> list[ChatMessage]:
        qu_prompt = "\n\n".join(m.content for m in self.builder.prompt(ctx))
        user = self.template.render(qu_prompt=qu_prompt, answer=answer_ts).strip()
        return [ChatMessage(role="system", content=self.system), ChatMessage(role="user", content=user)]

    def judge(self, ctxs: list[QueryContext], answers_ts: list[str]) -> list[Verdict]:
        """One verdict per (context, TypeScript-style answer), same order as the input."""
        raws = self.runner.generate([self.prompt(c, a) for c, a in zip(ctxs, answers_ts)])
        return [parse_verdict(r) for r in raws]
