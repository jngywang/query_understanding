"""Model output -> structured result. Includes validation and post-processing (the online quality safety net)."""

from __future__ import annotations

import re

import orjson
from pydantic import ValidationError

from qu.schemas import Label, QueryContext, Segment, Task1Output, Task2Output

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


class ParseError(ValueError):
    pass


def _extract_json(text: str) -> dict:
    m = _JSON_RE.search(text)
    if not m:
        raise ParseError(f"no json in output: {text[:200]!r}")
    try:
        return orjson.loads(m.group(0))
    except orjson.JSONDecodeError as e:
        raise ParseError(str(e)) from e


def parse_task1(text: str, ctx: QueryContext) -> Task1Output:
    try:
        return Task1Output.model_validate(_extract_json(text))
    except (ParseError, ValidationError):
        # ★ Business logic: fallback strategy. Currently: label the whole original query as others (downstream Solr uses a plain should)
        # TODO(business): replace with a better fallback (e.g. rule-based location/salary recognizers)
        return Task1Output(corrected_query=ctx.query, segments=[Segment(text=ctx.query, label=Label.OTHERS)])


def parse_task2(text: str, ctx: QueryContext) -> Task2Output:
    try:
        out = Task2Output.model_validate(_extract_json(text))
    except (ParseError, ValidationError):
        out = Task2Output(expanded_titles=[])
    # ★ Business logic: titles may only come from the two candidate paths; filter out hallucinated titles and fix the source
    cvr = {t.title.lower() for t in ctx.cvr_titles}
    tax = {t.title.lower() for t in ctx.taxonomy_titles}
    kept, seen = [], set()
    for t in out.expanded_titles:
        key = t.title.lower()
        if key in seen:
            continue
        if key in cvr:
            t.source = "cvr"
        elif key in tax:
            t.source = "taxonomy"
        else:
            continue
        seen.add(key)
        kept.append(t)
    return Task2Output(expanded_titles=kept)
