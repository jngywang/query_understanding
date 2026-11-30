"""Unit tests that need neither docker nor a GPU."""

import pytest

from qu.common.io import read_jsonl
from qu.common.normalize import normalize_query
from qu.config import GuardrailCfg, get_settings
from qu.eval.metrics import qu_metrics
from qu.output.guardrail import Guardrail
from qu.output.parser import parse_output, to_ts
from qu.prompts import PromptBuilder
from qu.schemas import CvrTitle, QueryContext, QUOutput, TaxonomyTitle

EXAMPLE = ('title("nurse");\n'
           'title_expansion(["registered nurse","licensed practical nurse"]);\n'
           'salary({ amount: 50, currency: "USD", unit: "hour" });\n'
           'location("Atlanta, GA");')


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


def test_prompt_has_context_and_query(ctx):
    b = PromptBuilder(get_settings())
    msgs = b.prompt(ctx)
    assert [m.role for m in msgs] == ["system", "user"]
    p = msgs[1].content
    assert "Java Developer" in p and "Backend Engineer" in p and ctx.query in p
    assert "(none)" in b.user_prompt(ctx.without_cvr())


def test_parse_example():
    o = parse_output(EXAMPLE)
    assert o.titles[0].title == "nurse"
    assert o.titles[0].expansions == ["registered nurse", "licensed practical nurse"]
    assert o.salary[0].amount == 50 and o.salary[0].unit == "hour"
    assert o.location == ["Atlanta, GA"]


def test_parse_multi_title_and_garbage():
    o = parse_output('title("a");\ntitle_expansion(["x"]);\ntitle("b");\ntitle_expansion(["y", "b"]);\n'
                     'salary({ min: 1, max: 2, });\nlocation(broken;\nfoo("z");')
    assert [(t.title, t.expansions) for t in o.titles] == [("a", ["x"]), ("b", ["y"])]  # self-expansion dropped
    assert o.salary[0].min == 1 and o.salary[0].max == 2
    assert o.location == []
    assert parse_output("garbage") == QUOutput()


def test_ts_roundtrip():
    o = parse_output(EXAMPLE)
    assert parse_output(to_ts(o)) == o


def test_sample_gold_parses():
    for row in read_jsonl("data/sample/gold.jsonl"):
        assert parse_output(row["completion"][0]["content"]).titles


_VEC = {"nurse": [1.0, 0.0], "registered nurse": [0.9, 0.436], "astronaut": [0.0, 1.0]}


class _FakeEncoder:
    def encode_docs(self, texts):
        return [_VEC[t] for t in texts]


def test_guardrail_filters_low_similarity():
    o = parse_output('title("nurse");\ntitle_expansion(["registered nurse", "astronaut"]);')
    [g] = Guardrail(GuardrailCfg(threshold=0.75), _FakeEncoder()).apply([o])
    assert g.titles[0].expansions == ["registered nurse"]
    assert o.titles[0].expansions == ["registered nurse", "astronaut"]  # input untouched
    [off] = Guardrail(GuardrailCfg(enabled=False), _FakeEncoder()).apply([o])
    assert off.titles[0].expansions == ["registered nurse", "astronaut"]


def test_metrics():
    gold = parse_output(EXAMPLE)
    pred = parse_output('title("nurse");\ntitle_expansion(["registered nurse"]);\nlocation("Atlanta, GA");')
    m = qu_metrics([pred], [gold])
    assert m["title"]["f1"] == 1.0 and m["location"]["f1"] == 1.0
    assert m["title_expansion"]["p"] == 1.0 and m["title_expansion"]["r"] == 0.5
    assert m["salary"]["r"] == 0.0 and m["exact_match"] == 0.0
    assert qu_metrics([gold], [gold])["exact_match"] == 1.0


def test_local_backend_targets_local_endpoints():
    from qu.storage import clients

    s = get_settings()
    assert s.storage.backend == "local"
    ddb = clients.dynamodb_client(s)
    assert ddb.meta.endpoint_url == s.storage.dynamodb_endpoint
    assert ddb._request_signer._credentials.access_key == "local"  # never real AWS creds
    assert clients.opensearch_client(s).transport.hosts[0]["port"] == 9200


def test_local_backend_refuses_missing_endpoint():
    from qu.storage import clients

    s = get_settings().model_copy(deep=True)
    s.storage.dynamodb_endpoint = None
    with pytest.raises(ValueError, match="dynamodb_endpoint"):
        clients.dynamodb_client(s)


def test_unknown_backend_is_reported():
    from qu.storage import clients

    s = get_settings().model_copy(deep=True)
    s.storage.backend = "nope"
    with pytest.raises(ValueError, match="unknown storage.backend"):
        clients.redis_client(s)
