"""Unit tests that need neither docker nor a GPU."""

import pytest

from qu.common.normalize import normalize_query
from qu.config import get_settings
from qu.inference.parser import parse_task1, parse_task2
from qu.prompts import PromptBuilder
from qu.schemas import CvrTitle, Label, QueryContext, Task1Output, TaskName, TaxonomyTitle


@pytest.fixture
def ctx():
    return QueryContext(
        query="senoir java developr nyc",
        query_norm="senoir java developr nyc",
        cvr_titles=[CvrTitle(title="Java Developer", cvr=0.15)],
        taxonomy_titles=[TaxonomyTitle(title_id="T102", title="Backend Engineer")],
    )


def test_normalize():
    assert normalize_query("  Senior  C++ Developer!! ") == "senior c++ developer"


def test_prompt_renders_both_tasks(ctx):
    b = PromptBuilder(get_settings())
    for t in TaskName:
        p = b.user_prompt(t, ctx)
        assert "Java Developer" in p and "Backend Engineer" in p and ctx.query in p
    assert "(none)" in b.user_prompt(TaskName.TASK2, ctx.without_cvr())


def test_parse_task1_ok_and_fallback(ctx):
    raw = ('{"corrected_query": "senior java developer nyc", "segments": ['
           '{"text": "senior java developer", "label": "title"}, {"text": "nyc", "label": "location"}]}')
    out = parse_task1(raw, ctx)
    assert out.segments[1].label == Label.LOCATION
    bad = parse_task1("garbage", ctx)
    assert bad.segments[0].label == Label.OTHERS


def test_task1_segments_must_cover():
    with pytest.raises(ValueError):
        Task1Output.model_validate({"corrected_query": "a b", "segments": [{"text": "a", "label": "title"}]})


def test_parse_task2_filters_hallucination(ctx):
    raw = ('{"expanded_titles": [{"title": "Java Developer", "source": "taxonomy"},'
           '{"title": "Backend Engineer", "source": "taxonomy"}, {"title": "Astronaut", "source": "taxonomy"}]}')
    out = parse_task2(raw, ctx)
    assert [(t.title, t.source) for t in out.expanded_titles] == [
        ("Java Developer", "cvr"), ("Backend Engineer", "taxonomy")]


def test_task_homogeneous_sampler():
    pytest.importorskip("torch")
    from qu.training.sampler import TaskHomogeneousBatchSampler

    tasks = ["task1"] * 10 + ["task2"] * 7
    s = TaskHomogeneousBatchSampler(tasks, batch_size=3, grad_accum=2, unit="step")
    batches = list(s)
    assert sorted(i for b in batches for i in b) == list(range(17))
    for b in batches:
        assert len({tasks[i] for i in b}) == 1
