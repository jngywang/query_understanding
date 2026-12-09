"""Unit tests that need neither docker nor a GPU."""

import pytest

from qu.common.io import read_jsonl
from qu.common.normalize import normalize_query
from qu.config import GuardrailCfg, get_settings
from qu.eval.metrics import qu_metrics
from qu.inference.guardrail import Guardrail
from qu.inference.parser import parse_output, to_ts
from qu.prompt import PromptBuilder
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
        cvr_titles=[CvrTitle(title="Java Developer", applies=30)],
        taxonomy_titles=[TaxonomyTitle(title_id="T102", title="Backend Engineer")],
    )


def test_normalize():
    assert normalize_query("  Senior  C++ Developer!! ") == "senior c++ developer"


def test_prompt_has_context_and_query(ctx):
    b = PromptBuilder(get_settings())
    msgs = b.prompt(ctx)
    assert [m.role for m in msgs] == ["system", "user"]
    assert msgs[1].content == "senoir java developr nyc [Backend Engineer | Java Developer (30) |  | ]"
    assert b.user_prompt(ctx.without_cvr()) == "senoir java developr nyc [Backend Engineer |  |  | ]"
    assert "title_expansion" in msgs[0].content  # rules + examples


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


_VEC = {"Registered Nurses": [1.0, 0.0], "registered nurse": [0.9, 0.436], "astronaut": [0.0, 1.0]}


class _FakeEncoder:
    def encode_docs(self, texts):
        return [_VEC[t] for t in texts]


def test_guardrail_compares_expansions_with_taxonomy_title():
    # title is an abbreviation; expansions are compared with the retrieved O*NET title, not with "rn"
    o = parse_output('title("rn");\ntitle_expansion(["registered nurse", "astronaut"]);')
    [g] = Guardrail(GuardrailCfg(threshold=0.75), _FakeEncoder()).apply([o], ["Registered Nurses"])
    assert g.titles[0].expansions == ["registered nurse"]
    assert o.titles[0].expansions == ["registered nurse", "astronaut"]  # input untouched
    [off] = Guardrail(GuardrailCfg(enabled=False), _FakeEncoder()).apply([o], ["Registered Nurses"])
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


def test_taxonomy_hybrid_query_fetches_candidates_and_keeps_top_k():
    from qu.storage.taxonomy_store import TaxonomyStore

    store = TaxonomyStore.__new__(TaxonomyStore)   # no OpenSearch / encoder needed for the body
    store.s = get_settings()
    n = store._n(1)
    assert n == store.s.retrieval.hybrid_candidates
    body = store._hybrid_body("night shift rn", [0.1, 0.2], n)
    bm25, knn = body["query"]["hybrid"]["queries"]
    assert bm25["multi_match"]["query"] == "night shift rn"
    assert knn["knn"]["embedding"] == {"vector": [0.1, 0.2], "k": n}
    assert body["size"] == n
    hits = [{"_source": {"title_id": f"T{i}", "title": f"t{i}"}, "_score": 1 / (60 + i)} for i in range(1, 4)]
    assert [t.title_id for t in TaxonomyStore._parse({"hits": {"hits": hits}}, 1)] == ["T1"]


def test_opensearch_schemas_render():
    from qu.infra import SCHEMA_DIR, _render

    s = get_settings()
    idx = _render(SCHEMA_DIR / "opensearch_taxonomy_index.json", EMBEDDING_DIM=s.embedding.dim,
                  SEARCH_PIPELINE=s.storage.taxonomy_search_pipeline)
    assert idx["settings"]["index"]["search.default_pipeline"] == s.storage.taxonomy_search_pipeline
    assert idx["mappings"]["properties"]["embedding"]["dimension"] == s.embedding.dim
    assert idx["mappings"]["properties"]["title"]["type"] == "text"   # BM25 needs analyzed text
    pipe = _render(SCHEMA_DIR / "opensearch_taxonomy_rrf_pipeline.json",
                   RRF_RANK_CONSTANT=s.retrieval.rrf_rank_constant)
    ranker = pipe["phase_results_processors"][0]["score-ranker-processor"]["combination"]
    assert ranker == {"technique": "rrf", "rank_constant": s.retrieval.rrf_rank_constant}


def test_unknown_backend_is_reported():
    from qu.storage import clients

    s = get_settings().model_copy(deep=True)
    s.storage.backend = "nope"
    with pytest.raises(ValueError, match="unknown storage.backend"):
        clients.redis_client(s)


def test_select_cvr_sorts_truncates():
    from qu.config import RetrievalCfg
    from qu.context import select_cvr

    raw = [{"title": f"t{i}", "applies": n} for i, n in enumerate([10, 50, 1, 30])]
    assert [t.title for t in select_cvr(raw, RetrievalCfg(top_cvr_k=2))] == ["t1", "t3"]
    assert select_cvr(None, RetrievalCfg()) == []


def _write_engagement_csv(path, rows):
    """rows: (query, freq, applies to Registered Nurses; 0 = no CVR)"""
    import csv

    from qu.data.engagement_csv_to_parquet import COLUMNS
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for q, freq, n in rows:
            w.writerow([q, freq, "29-1141.00", "Registered Nurses", *(["Registered Nurses", n] if n else ["", ""]), "", "", "", ""])


def test_engagement_csv_to_parquet_merges_and_streams_in_batches(tmp_path):
    from qu.common.io import batched, iter_parquet
    from qu.data import engagement_csv_to_parquet

    out = tmp_path / "s.parquet"
    (tmp_path / "s.csv").write_text(
        "query,freq,onet_code,onet,cvr1,applies1,cvr2,applies2,cvr3,applies3\n"
        "java developer,900,15-1252.00,Software Developers,Software Developers,30,Computer Programmers,12,Web Developers,9\n"
        "Java  Developer,40,15-1252.00,Software Developers,Software Developers,4,,,,\n"
        "astronaut,12,17-2011.00,Aerospace Engineers,,,,,,\n")
    assert engagement_csv_to_parquet.run(str(tmp_path / "s.csv"), str(out)) == {"queries": 2, "with_cvr": 1}
    rows = {r["query_norm"]: r for r in iter_parquet(out)}
    assert rows["astronaut"]["cvr_titles"] == []
    java = rows["java developer"]  # "Java  Developer" merged in
    assert java["freq"] == 940 and java["onet_code"] == "15-1252.00"
    assert java["cvr_titles"] == [{"title": "Software Developers", "applies": 34},
                                  {"title": "Computer Programmers", "applies": 12}, {"title": "Web Developers", "applies": 9}]

    big = tmp_path / "big.csv"
    _write_engagement_csv(big, [(f"q{i}", 50, 1) for i in range(300)])
    engagement_csv_to_parquet.run(str(big), str(tmp_path / "big.parquet"))
    assert [len(c) for c in batched(iter_parquet(tmp_path / "big.parquet"), 256)] == [256, 44]


def test_engagement_csv_rejects_bad_rows(tmp_path):
    from qu.data import engagement_csv_to_parquet

    bad = tmp_path / "bad.csv"
    _write_engagement_csv(bad, [("nurse", 50, -1)])
    with pytest.raises(ValueError, match="line 2"):
        engagement_csv_to_parquet.run(str(bad), str(tmp_path / "x.parquet"))


def test_onet_taxonomy_flat(tmp_path):
    from qu.data import onet_taxonomy

    (tmp_path / f"{onet_taxonomy.OCCUPATIONS}.txt").write_text(
        "O*NET-SOC Code\tTitle\tDescription\n"
        "29-1141.00\tRegistered Nurses\tx\n"
        "15-2051.00\tData Scientists\tx\n")
    (tmp_path / f"{onet_taxonomy.REPORTED_TITLES}.txt").write_text(
        "O*NET-SOC Code\tReported Job Title\tShown in My Next Move\n"
        "29-1141.00\tStaff Nurse\tY\n"
        "29-1141.00\tstaff nurse\tN\n"
        "29-1141.00\tRegistered Nurses\tN\n"
        "99-9999.00\tUnknown\tN\n")
    (tmp_path / f"{onet_taxonomy.ALTERNATE_TITLES}.txt").write_text(
        "O*NET-SOC Code\tTitle\tAlternate Title\tShort Title\tSource(s)\n"
        "29-1141.00\tRegistered Nurses\tRegistered Nurse\tRN\t04\n"
        "29-1141.00\tRegistered Nurses\tSTAFF NURSE\tn/a\t04\n")
    out = tmp_path / "tax.jsonl"
    assert onet_taxonomy.run(str(tmp_path), str(out)) == {"occupations": 2, "with_aliases": 1}
    docs = {d["title_id"]: d for d in read_jsonl(out)}
    assert docs["29-1141.00"] == {"title_id": "29-1141.00", "title": "Registered Nurses",
                                  "aliases": ["Staff Nurse", "Registered Nurse", "RN"]}
    assert docs["15-2051.00"] == {"title_id": "15-2051.00", "title": "Data Scientists", "aliases": []}
    assert onet_taxonomy.soc_major_group("29-1141.00") == "29"
    with pytest.raises(ValueError, match="major group"):
        onet_taxonomy.soc_major_group("98-0000.00")


# ---------------- model runners / LLM-as-judge / teacher + student data (no network: fake OpenAI client) ----------------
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
    from qu.data.judge import parse_verdict

    ok = '{"title_ok": true, "expansions_ok": true, "salary_ok": true, "location_ok": true, "other_ok": true, "passed": true, "reason": ""}'
    assert parse_verdict(f"```json\n{ok}\n```").passed
    # passed is forced false when any field fails
    assert not parse_verdict(ok.replace('"salary_ok": true', '"salary_ok": false')).passed
    for bad in ["", "no json here", '{"passed": "maybe"}', "{not json}"]:
        v = parse_verdict(bad)
        assert not v.passed and v.reason


def test_judge_sees_the_qu_prompt_and_answer(ctx):
    from qu.data.judge import LLMJudge

    seen = []

    def reply(text):
        seen.append(text)
        ok = "nurse" in text and "senoir java developr nyc" in text and "Java Developer" in text
        return ('{"title_ok": %s, "expansions_ok": true, "salary_ok": true, "location_ok": true, "other_ok": true, "passed": true}'
                % ("true" if ok else "false"))

    s = get_settings()
    [v] = LLMJudge(s, runner=_openai_runner(reply), builder=PromptBuilder(s)).judge([ctx], ['title("nurse");'])
    assert v.passed  # judge prompt holds the query, its CVR context and the candidate answer
    assert "title_expansion" in seen[0]  # the task rules too


def test_sample_balanced():
    from collections import Counter

    from qu.data.build_teacher import sample_balanced, soc

    freq = get_settings().frequency

    def rows(group, n_head, n_tail):
        return [{"query": f"{group} {i}", "freq": 500 if i < n_head else 5, "onet_code": f"{group}-1011.00"}
                for i in range(n_head + n_tail)]

    data = rows("29", 1000, 1000) + rows("15", 300, 50) + rows("53", 3, 40) + rows("11", 5, 0)
    out = sample_balanced(data, 460, freq, seed=1)  # quota: 460 / 23 groups / 2 = 10 high + 10 low
    assert Counter((soc(r), freq.is_head(r["freq"])) for r in out) == {
        ("29", True): 10, ("29", False): 10, ("15", True): 10, ("15", False): 10, ("53", True): 3, ("53", False): 3}
    assert out == sample_balanced(data, 460, freq, seed=1) != sample_balanced(data, 460, freq, seed=2)
    assert len(sample_balanced(rows("29", 3, 3) * 2, 460, freq)) == 6  # duplicates skipped
    with pytest.raises(ValueError, match="head_min_freq"):
        sample_balanced(rows("29", 5, 0), 460, freq)


class _FakeRetriever:
    def get_batch(self, queries, cvr_titles=None):
        from qu.context import select_cvr

        s = get_settings()
        return [QueryContext(query=q, query_norm=normalize_query(q), cvr_titles=select_cvr(c, s.retrieval),
                             taxonomy_titles=[TaxonomyTitle(title_id="T1", title="Nurse Practitioner")])
                for q, c in zip(queries, cvr_titles or [None] * len(queries))]


_PASS = '{"title_ok": true, "expansions_ok": true, "salary_ok": true, "location_ok": true, "other_ok": true, "passed": true}'
_FAIL = '{"title_ok": false, "expansions_ok": true, "salary_ok": true, "location_ok": true, "other_ok": true, "passed": false, "reason": "x"}'


def test_build_teacher_labels_judges_and_splits(tmp_path):
    from qu.data import build_teacher, engagement_csv_to_parquet
    from qu.data.judge import LLMJudge

    queries = [f"nurse {i}" for i in range(40)] + ["astronaut", "gibberish"]
    _write_engagement_csv(tmp_path / "engagement.csv", [(q, 500 if i % 2 else 5, 1)
                                           for i, q in enumerate(queries)])
    engagement_csv_to_parquet.run(str(tmp_path / "engagement.csv"), str(tmp_path / "in.parquet"))

    def label(prompt):
        q = prompt.split(" [")[0]
        return "" if q == "gibberish" else f'title("{q}");\ntitle_expansion(["registered nurse"]);'

    s = get_settings()
    judge = LLMJudge(s, runner=_openai_runner(lambda p: _FAIL if 'title("astronaut")' in p else _PASS))
    counts = build_teacher.run(s, str(tmp_path / "in.parquet"), str(tmp_path / "teacher"), limit=2000, eval_ratio=0.2,
                           cvr_drop_prob=0.5, batch_size=16, retriever=_FakeRetriever(), labeler=_openai_runner(label), judge=judge)
    assert counts["sampled"] == 42 and counts["rejected"] == 2  # judge fail + empty label
    assert counts["train"] + counts["eval"] == 40 and counts["eval_no_cvr"] == counts["eval"]
    rejected = {r["query"]: r["verdict"]["reason"] for r in read_jsonl(tmp_path / "teacher" / "rejected.jsonl")}
    assert rejected == {"astronaut": "x", "gibberish": "empty or unparseable label"}
    train = list(read_jsonl(tmp_path / "teacher" / "train.jsonl"))
    assert set(counts["train_cvr"]) == {"given", "dropped"} and 0 < counts["train_head"] < counts["train"]
    for r in train:  # CVR title is in the input only where it was not dropped
        assert ("Registered Nurses (1)" in r["prompt"][1]["content"]) == (r["meta"]["cvr"] == "given")
        assert r["meta"]["head"] or r["meta"]["cvr"] == "given"  # only high-frequency queries lose their CVR
    assert all(r["meta"]["cvr"] == "given" for r in read_jsonl(tmp_path / "teacher" / "eval.jsonl"))
    ex = train[0]
    assert ex["completion"][0]["content"].startswith('title("nurse') and ex["prompt"][1]["content"].startswith("nurse")


def test_build_student_judge_filters(tmp_path):
    from qu.common.io import write_jsonl
    from qu.data import build_student
    from qu.data.judge import LLMJudge
    from qu.schemas import QUResult

    def row(q, title, freq):
        ctx = QueryContext(query=q, query_norm=q, cvr_titles=[CvrTitle(title="Registered Nurses", applies=7)],
                           taxonomy_titles=[TaxonomyTitle(title_id="29-1141.00", title="Registered Nurses")])
        out = parse_output(f'title("{title}");')
        return {"freq": freq, "onet_code": "29-1141.00", "ctx": ctx.model_dump(),
                "result": QUResult(query=q, query_norm=q, output=out, model_version="t").model_dump()}

    write_jsonl(tmp_path / "t.jsonl", [row(f"q{i}", "nurse", 500 if i < 5 else 5) for i in range(9)]
                + [row("bad", "astronaut", 5)])
    s = get_settings()
    judge = LLMJudge(s, runner=_openai_runner(lambda p: _FAIL if 'title("astronaut")' in p else _PASS))
    on = build_student.run(s, str(tmp_path / "t.jsonl"), str(tmp_path / "on"), exclude_path=None, judge=judge)
    assert on["train"] + on["eval"] == 9 and on["rejected"] == 1
    off = build_student.run(s, str(tmp_path / "t.jsonl"), str(tmp_path / "off"), exclude_path=None, judge=False)
    assert off["train"] + off["eval"] == 10 and off["rejected"] == 0
    assert off["train_cvr"] == {"dropped": off["train"]}
    assert all("(7)" not in r["prompt"][1]["content"] for r in read_jsonl(tmp_path / "off" / "train.jsonl"))


def test_sample_balanced_cvr_only_fills_low_frequency():
    from collections import Counter

    from qu.data.build_teacher import sample_balanced

    def rows(name, n, freq, cvr):
        return [{"query": f"{name} {i}", "freq": freq, "onet_code": "29-1141.00", "cvr_titles": cvr} for i in range(n)]

    data = rows("head", 8, 500, ["x"]) + rows("head none", 50, 500, []) + rows("tail", 3, 5, ["x"]) + rows("tail none", 50, 5, [])
    out = sample_balanced(data, 460, get_settings().frequency, cvr_only=True)
    assert Counter(r["query"].rsplit(" ", 1)[0] for r in out) == {"head": 8, "tail": 3, "tail none": 5}


def test_generate_caches_only_high_frequency(tmp_path, monkeypatch):
    from qu.data import engagement_csv_to_parquet
    from qu.inference import batch_teacher as g

    cached = []

    class Retriever(_FakeRetriever):
        context_hash = staticmethod(lambda ctx: "h")

    class Cache:
        def bulk_put(self, results):
            cached.extend(r.query_norm for r in results)

    monkeypatch.setattr(g, "Encoder", lambda cfg: None)
    monkeypatch.setattr(g, "ContextRetriever", type("R", (Retriever,), {"__init__": lambda self, s, e: None}))
    monkeypatch.setattr(g, "Guardrail", lambda cfg, e: None)
    monkeypatch.setattr(g, "CacheStore", lambda s, ttl_days: Cache())
    monkeypatch.setattr(g, "build_runner", lambda cfg: _openai_runner(lambda p: 'title("nurse");'))
    _write_engagement_csv(tmp_path / "c.csv", [("head cvr", 500, 1),
                                        ("head no cvr", 500, 0),
                                        ("tail cvr", 5, 1)])
    engagement_csv_to_parquet.run(str(tmp_path / "c.csv"), str(tmp_path / "in.parquet"))
    assert g.run(get_settings(), str(tmp_path / "in.parquet"), str(tmp_path / "out.jsonl")) == 3
    assert cached == ["head cvr", "head no cvr"]
    assert [r["freq"] for r in read_jsonl(tmp_path / "out.jsonl")] == [500, 500, 5]


def test_trained_roles_resolve_model_from_training_yaml():
    from qu.config import ModelCfg
    from qu.inference.model_runner import resolve_model
    from qu.training.trainer import read_train_config

    t = read_train_config("configs/teacher.yaml")
    assert t.base_model == "meta-llama/Meta-Llama-3-8B-Instruct" and t.lora
    assert t.inference_path == "outputs/teacher-8b/merged"
    s = read_train_config("configs/student.yaml")
    assert s.base_model == "Qwen/Qwen2.5-1.5B-Instruct" and not s.lora
    assert s.inference_path == "outputs/student-1.5b/final"  # full fine-tune: no merge

    m = get_settings().models
    assert resolve_model(m.teacher) == t.inference_path and resolve_model(m.student) == s.inference_path
    assert resolve_model(ModelCfg(backend="hf", model="x", train_config="configs/teacher.yaml")) == "x"
    with pytest.raises(ValueError, match="needs `model` or `train_config`"):
        resolve_model(ModelCfg(backend="hf"))
