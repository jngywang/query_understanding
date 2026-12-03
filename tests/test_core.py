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
           'location("Atlanta, GA");\n'
           'other("job");')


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
    assert o.other == ["job"]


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
    ref = parse_output(EXAMPLE)
    pred = parse_output('title("nurse");\ntitle_expansion(["registered nurse"]);\nlocation("Atlanta, GA");')
    m = qu_metrics([pred], [ref])
    assert m["title"]["f1"] == 1.0 and m["location"]["f1"] == 1.0
    assert m["title_expansion"]["p"] == 1.0 and m["title_expansion"]["r"] == 0.5
    assert m["salary"]["r"] == 0.0 and m["exact_match"] == 0.0
    assert qu_metrics([ref], [ref])["exact_match"] == 1.0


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


def test_select_cvr_filters_sorts_truncates():
    from qu.config import RetrievalCfg
    from qu.context.retriever import select_cvr

    raw = [{"title": f"t{i}", "cvr": c, "clicks": 10, "applies": 1} for i, c in enumerate([0.1, 0.5, 0.01, 0.3])]
    out = select_cvr(raw, RetrievalCfg(top_cvr_k=2, min_cvr=0.05))
    assert [t.title for t in out] == ["t1", "t3"]
    assert select_cvr(None, RetrievalCfg()) == []


def _write_cvr_csv(path, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query", "title", "clicks", "applies", "cvr"])
        w.writerows(rows)


def test_cvr_csv_to_parquet_groups_and_streams_in_batches(tmp_path):
    from qu.common.io import batched, iter_parquet
    from qu.data import cvr_csv_to_parquet

    out = tmp_path / "s.parquet"
    stats = cvr_csv_to_parquet.run("data/sample/cvr.csv", str(out))
    assert stats == {"queries": 5, "with_conversion": 4}  # "astronaut" has no applies -> dropped
    rows = {r["query_norm"]: r for r in iter_parquet(out)}
    assert "astronaut" not in rows
    java = rows["java developer"]["cvr_titles"]
    assert [t["title"] for t in java] == ["Software Developers", "Computer Programmers", "Web Developers"]
    assert java[0]["clicks"] == 220 and java[0]["applies"] == 34  # "Java  Developer" merged in

    big = tmp_path / "big.csv"
    _write_cvr_csv(big, [(f"q{i}", "Registered Nurses", 10, 1, 0.1) for i in range(300)])
    cvr_csv_to_parquet.run(str(big), str(tmp_path / "big.parquet"))
    assert [len(c) for c in batched(iter_parquet(tmp_path / "big.parquet"), 256)] == [256, 44]


def test_cvr_csv_rejects_bad_rows(tmp_path):
    from qu.data import cvr_csv_to_parquet

    bad = tmp_path / "bad.csv"
    _write_cvr_csv(bad, [("nurse", "Registered Nurses", 5, 9, 0.2)])  # applies > clicks
    with pytest.raises(ValueError, match="line 2"):
        cvr_csv_to_parquet.run(str(bad), str(tmp_path / "x.parquet"))


def test_onet_taxonomy_flat(tmp_path):
    from qu.data import onet_taxonomy

    (tmp_path / "Occupation Data.txt").write_text(
        "O*NET-SOC Code\tTitle\tDescription\n"
        "29-1141.00\tRegistered Nurses\tx\n"
        "15-2051.00\tData Scientists\tx\n")
    (tmp_path / "Sample of Reported Titles.txt").write_text(
        "O*NET-SOC Code\tReported Job Title\tShown in My Next Move\n"
        "29-1141.00\tStaff Nurse\tY\n"
        "29-1141.00\tstaff nurse\tN\n"
        "29-1141.00\tRegistered Nurses\tN\n"
        "99-9999.00\tUnknown\tN\n")
    out = tmp_path / "tax.jsonl"
    assert onet_taxonomy.run(str(tmp_path), str(out)) == {"occupations": 2, "with_aliases": 1}
    docs = {d["title_id"]: d for d in read_jsonl(out)}
    assert docs["29-1141.00"] == {"title_id": "29-1141.00", "title": "Registered Nurses", "aliases": ["Staff Nurse"],
                                  "category": "Healthcare Practitioners and Technical"}
    assert docs["15-2051.00"]["category"] == "Computer and Mathematical"
    with pytest.raises(ValueError, match="major group"):
        onet_taxonomy.category("98-0000.00")


# ---------------- model runners / LLM-as-judge / SFT + distill data (no network: fake OpenAI client) ----------------
class _FakeOpenAI:
    """Stands in for openai.OpenAI: chat.completions.create(messages=...) -> reply(last user message)."""

    def __init__(self, reply):
        from types import SimpleNamespace as NS

        def create(model, messages, **kw):
            out = reply(messages[-1]["content"])
            if isinstance(out, Exception):
                raise out
            return NS(choices=[NS(message=NS(content=out))])

        self.chat = NS(completions=NS(create=create))


def _openai_runner(reply, max_workers=4):
    from qu.inference.runners.openai import OpenAIRunner

    return OpenAIRunner("fake-model", max_workers=max_workers, client=_FakeOpenAI(reply))


def _chat(text):
    from qu.schemas import ChatMessage

    return [ChatMessage(role="user", content=text)]


def test_build_runner_by_backend_name(monkeypatch):
    from qu.config import ModelCfg
    from qu.inference.model_runner import build_runner
    from qu.inference.runners.openai import OpenAIRunner

    monkeypatch.setenv("OPENAI_API_KEY", "test")  # the client checks for a key at construction; no request is sent
    r = build_runner(ModelCfg(backend="openai", model="m", base_url="http://localhost:1/v1"))
    assert isinstance(r, OpenAIRunner) and r.model == "m"
    with pytest.raises(ValueError, match="qu/inference/runners/nope.py"):
        build_runner(ModelCfg(backend="nope", model="m"))


def test_openai_runner_keeps_order_and_survives_failures():
    import random as _r
    import time as _t

    def reply(text):
        _t.sleep(_r.random() / 100)  # finish out of order
        return RuntimeError("boom") if text == "bad" else text.upper()

    out = _openai_runner(reply).generate([_chat(x) for x in ["a", "b", "bad", "c", "d"]])
    assert out == ["A", "B", "", "C", "D"]


def test_parse_verdict():
    from qu.judge import parse_verdict

    ok = '{"title_ok": true, "expansions_ok": true, "salary_ok": true, "location_ok": true, "other_ok": true, "passed": true, "reason": ""}'
    assert parse_verdict(f"```json\n{ok}\n```").passed
    # passed is forced false when any field fails
    assert not parse_verdict(ok.replace('"salary_ok": true', '"salary_ok": false')).passed
    for bad in ["", "no json here", '{"passed": "maybe"}', "{not json}"]:
        v = parse_verdict(bad)
        assert not v.passed and v.reason


def test_judge_sees_the_qu_prompt_and_answer(ctx):
    from qu.judge import LLMJudge

    seen = []

    def reply(text):
        seen.append(text)
        ok = "nurse" in text and "senoir java developr nyc" in text and "Java Developer" in text
        return ('{"title_ok": %s, "expansions_ok": true, "salary_ok": true, "location_ok": true, "other_ok": true, "passed": true}'
                % ("true" if ok else "false"))

    s = get_settings()
    [v] = LLMJudge(s, runner=_openai_runner(reply), builder=PromptBuilder(s)).judge([ctx], ['title("nurse");'])
    assert v.passed  # judge prompt holds the query, its CVR context and the candidate answer
    assert "### Context" in seen[0]


def test_sample_rows_reservoir():
    from qu.data.build_sft import sample_rows

    rows = [{"query": f"q{i}"} for i in range(1000)]
    a, b = sample_rows(rows, 50, seed=1), sample_rows(rows, 50, seed=1)
    assert a == b and len(a) == 50 and len({r["query"] for r in a}) == 50
    assert sample_rows(rows, 50, seed=1) != sample_rows(rows, 50, seed=2)
    assert len(sample_rows(rows[:10] + rows[:10], 50)) == 10  # fewer rows than limit: all (deduplicated)


class _FakeRetriever:
    def get_batch(self, queries, cvr_titles=None):
        from qu.context.retriever import select_cvr

        s = get_settings()
        return [QueryContext(query=q, query_norm=normalize_query(q), cvr_titles=select_cvr(c, s.retrieval),
                             taxonomy_titles=[TaxonomyTitle(title_id="T1", title="Nurse Practitioner")])
                for q, c in zip(queries, cvr_titles or [None] * len(queries))]


_PASS = '{"title_ok": true, "expansions_ok": true, "salary_ok": true, "location_ok": true, "other_ok": true, "passed": true}'
_FAIL = '{"title_ok": false, "expansions_ok": true, "salary_ok": true, "location_ok": true, "other_ok": true, "passed": false, "reason": "x"}'


def test_build_sft_labels_judges_and_splits(tmp_path):
    from qu.data import build_sft, cvr_csv_to_parquet
    from qu.judge import LLMJudge

    queries = [f"nurse {i}" for i in range(40)] + ["astronaut", "gibberish"]
    _write_cvr_csv(tmp_path / "cvr.csv", [(q, "Registered Nurses", 10, 1, 0.1) for q in queries])
    cvr_csv_to_parquet.run(str(tmp_path / "cvr.csv"), str(tmp_path / "in.parquet"))

    def label(prompt):
        q = prompt.rsplit("### Query", 1)[1].strip()
        return "" if q == "gibberish" else f'title("{q}");\ntitle_expansion(["registered nurse"]);'

    s = get_settings()
    judge = LLMJudge(s, runner=_openai_runner(lambda p: _FAIL if 'title("astronaut")' in p else _PASS))
    counts = build_sft.run(s, str(tmp_path / "in.parquet"), str(tmp_path / "sft"), limit=100, eval_ratio=0.2,
                           batch_size=16, retriever=_FakeRetriever(), labeler=_openai_runner(label), judge=judge)
    assert counts["sampled"] == 42 and counts["rejected"] == 2  # judge fail + empty label
    assert counts["train"] + counts["eval"] == 40 and counts["eval_no_cvr"] == counts["eval"]
    rejected = {r["query"]: r["verdict"]["reason"] for r in read_jsonl(tmp_path / "sft" / "rejected.jsonl")}
    assert rejected == {"astronaut": "x", "gibberish": "empty or unparseable label"}
    ex = next(read_jsonl(tmp_path / "sft" / "train.jsonl"))
    assert ex["completion"][0]["content"].startswith('title("nurse') and "### Query" in ex["prompt"][1]["content"]


def test_build_distill_judge_filters(tmp_path):
    from qu.common.io import write_jsonl
    from qu.data import build_distill
    from qu.judge import LLMJudge
    from qu.schemas import QUResult

    def row(q, title):
        ctx = QueryContext(query=q, query_norm=q)
        out = parse_output(f'title("{title}");')
        return {"ctx": ctx.model_dump(), "result_no_cvr": None,
                "result": QUResult(query=q, query_norm=q, output=out, model_version="t").model_dump()}

    write_jsonl(tmp_path / "t.jsonl", [row(f"q{i}", "nurse") for i in range(9)] + [row("bad", "astronaut")])
    s = get_settings()
    judge = LLMJudge(s, runner=_openai_runner(lambda p: _FAIL if 'title("astronaut")' in p else _PASS))
    on = build_distill.run(s, str(tmp_path / "t.jsonl"), str(tmp_path / "on"), exclude_path=None, judge=judge)
    assert on["train"] + on["eval"] == 9 and on["rejected"] == 1
    off = build_distill.run(s, str(tmp_path / "t.jsonl"), str(tmp_path / "off"), exclude_path=None, judge=False)
    assert off["train"] + off["eval"] == 10 and off["rejected"] == 0


def test_trained_roles_resolve_model_from_training_yaml():
    from qu.config import ModelCfg
    from qu.inference.model_runner import resolve_model
    from qu.training.trainer import read_train_config

    t = read_train_config("configs/sft_teacher_8b.yaml")
    assert t.base_model == "meta-llama/Meta-Llama-3-8B-Instruct" and t.lora
    assert t.inference_path == "outputs/teacher-8b-sft/merged"
    s = read_train_config("configs/distill_student.yaml")
    assert s.base_model == "Qwen/Qwen2.5-1.5B-Instruct" and not s.lora
    assert s.inference_path == "outputs/student-1.5b-distill/final"  # full fine-tune: no merge

    m = get_settings().models
    assert resolve_model(m.teacher) == t.inference_path and resolve_model(m.student) == s.inference_path
    assert resolve_model(ModelCfg(backend="hf", model="x", train_config="configs/sft_teacher_8b.yaml")) == "x"
    with pytest.raises(ValueError, match="needs `model` or `train_config`"):
        resolve_model(ModelCfg(backend="hf"))
