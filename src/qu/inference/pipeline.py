"""context -> prompt -> model -> parse -> guardrail. Shared by teacher batch generation and student online inference.

One prompt per query: the model writes title(), then that title's title_expansion(), then salary()/location(),
so the expansion is generated already conditioned on the title segment.
"""

from __future__ import annotations

from qu.inference.guardrail import Guardrail
from qu.inference.model_runner import ModelRunner
from qu.inference.parser import parse_output
from qu.prompt import PromptBuilder
from qu.schemas import QueryContext, QUResult


def run_contexts(runner: ModelRunner, builder: PromptBuilder, ctxs: list[QueryContext], model_version: str,
                 guardrail: Guardrail | None = None) -> tuple[list[QUResult], list[str]]:
    """Returns (structured results after guardrail, raw model outputs)."""
    raws = runner.generate([builder.prompt(c) for c in ctxs])
    outs = [parse_output(r) for r in raws]
    if guardrail is not None:
        outs = guardrail.apply(outs, [c.taxonomy_titles[0].title for c in ctxs])
    results = [QUResult(query=c.query, query_norm=c.query_norm, output=o, model_version=model_version, source="model")
               for c, o in zip(ctxs, outs)]
    return results, raws
