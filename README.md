# query_understanding

Query understanding for job search: four tasks, done together in one model call per query.

| Task | What it does | Example (`senoir java developr nyc 150k`) |
|------|--------------|-------------------------------------------|
| **Misspell** | correct spelling | `senoir java developr` → `senior java developer` |
| **Segmentation** | split the query into spans | `senior java developer` / `nyc` / `150k` |
| **Labeling** | label each span as `title` / `salary` / `location` / `other` (filler to delete; very conservative: only generic job-search / hiring words such as `job`, `hiring now`; anything informative or doubtful is never `other` and is kept) | `title` / `location` / `salary` |
| **Rewriting** | expand each title into related titles, ordered by relevance | `java developer`, `backend engineer` |

Every task uses the same context, fetched once per query and rendered into the prompt:

- **Top-CVR occupations** (up to 3): historical top-converting O*NET occupations for the same query, with their number of applies (offline only: carried on each row of the input parquet).
- **The query's own occupation**: the top O*NET occupation in the taxonomy (OpenSearch hybrid search: BM25 + EmbeddingGemma kNN, fused with RRF).

They tell the model which spelling is a real title, where a title span ends, what counts as a title, and which titles to rewrite into.
In production a cache miss has no CVR, so the context is taxonomy-only.

The output is TypeScript-style calls; each `title()` is immediately followed by its `title_expansion()`, so the rewrite is written already seeing the corrected title:

```ts
// prompt (user): query [own occupation | applied 1 | applied 2 | applied 3], missing = empty
// nurse job $50/h Atlant, GA [Registered Nurses | Registered Nurses (80) | Licensed Practical and Licensed Vocational Nurses (9) | Nursing Assistants (5)]
title("nurse");
title_expansion(["registered nurse", "licensed practical nurse"]);
salary({ amount: 50, currency: "USD", unit: "hour" });
location("Atlanta, GA");
other("job");
```

- **Guardrail** (after parsing; used in teacher generation, eval and production): each expansion is embedded and compared with the query's own occupation
  (the taxonomy O*NET title; not the model's title, which may be an abbreviation); expansions with cosine similarity below `guardrail.threshold` are dropped.

Production entry: `QUService.understand(query)` (`inference/service.py`) returns a `QUResult` whose `output` is
`{"titles": [{"title", "expansions"}], "salary": [...], "location": [...], "other": [...]}` (JSON via `model_dump`); `qu query "<q>"` prints it.
How it is exposed (service / RPC) and how it maps to search-engine queries are left to the serving side / downstream.

## System flow

```
           ┌──────────── context (fetched once per query, rendered into the prompt) ───────────────┐
 query ──▶ │ normalize ─▶ top CVR (carried on the input row)   +   OpenSearch taxonomy (BM25+kNN)  │
           └────────────────────────────────────────────────────────────────────────────────────────┘
① Storage    qu data onet-taxonomy (O*NET → flat taxonomy) ─▶ qu ingest taxonomy ;  qu data engagement-csv-to-parquet (local stand-in for the Spark engagement export)
② Teacher    query+CVR parquet ─▶ qu data teacher (sample ─▶ labeler LLM ─▶ LLM-as-judge) ─▶ qu train teacher (Llama3-8B-Instruct, QLoRA) ─▶ merge ─▶ eval
③ Generate   query + cvr_titles parquet ─▶ qu generate (vLLM + guardrail) ─▶ DynamoDB query_cache  +  teacher_outputs.jsonl
④ Student    qu data student (LLM-as-judge ─▶ CVR removed from the input) ─▶ qu train student (1.5B / 0.6B) ─▶ eval on the same split (no CVR)
⑤ Inference  QUService: query ─▶ normalize ─▶ Redis ─▶ DynamoDB cache ─▶ (miss) taxonomy-only context + student ─▶ parse + guardrail
```

## CLI commands
```
qu
├── infra    up | down
├── ingest   taxonomy
├── data     onet-taxonomy | engagement-csv-to-parquet | teacher | student
├── train    teacher | student | merge
├── generate
├── eval
├── query
└── context
```

## Design notes

- **One prompt definition**: SFT, teacher generation, student distillation and online inference all go through `PromptBuilder`, avoiding train/serve skew.
- **Training data is LLM-labeled and judge-filtered**: teacher data = labeler LLM (`models.labeler`) over sampled queries; student data = teacher outputs. Both pass LLM-as-judge (`models.judge`) before they are written; failures go to `rejected.jsonl`. All four models (labeler / judge / teacher / student) are set in `configs/base.yaml` under `models:`; each `backend` maps to `src/qu/inference/runners/<backend>.py`.
- **Training = TRL `SFTTrainer` + PEFT**: one `train()` (`src/qu/training/trainer.py`) for both models; data is conversational prompt/completion, loss only on the completion (`completion_only_loss`). The training yaml's `lora.enabled` decides the method: teacher = LoRA on a 4bit model (QLoRA, then `qu train merge`), student = full fine-tune.
- **Two-step eval against the teacher eval split** (offline, after training): `just eval-teacher` (teacher on `data/teacher/eval.jsonl`, full context), then `just eval-student` (student on `data/teacher/eval_no_cvr.jsonl`: same split, CVR removed). Those queries are excluded from student data. `eval_no_cvr.jsonl` is not used during training.
- **High- and low-frequency queries** (`frequency.head_min_freq`): teacher and student training sets are half / half, with the same quota for each SOC major group (first two digits of the `onet` code). `qu generate` runs on all queries but caches only the high-frequency ones, whether or not they have CVR.
- **Cold start**: the prompt shows one example with CVR (use it) and one without (rely on own knowledge). Part of the teacher's high-frequency train queries get their CVR removed from the input on purpose (`cvr_drop_prob`); low-frequency ones are used as they are.
- **Student inputs match production**: on a cache miss production only queries OpenSearch, so the student's input never has CVR. The label is what the teacher wrote seeing the CVR. Queries without CVR are only used to fill up the low-frequency half.
- **Guardrail on expansions**: `inference/guardrail.py` drops expansions whose embedding similarity to the query's taxonomy O*NET title is below the threshold; applied to teacher results before caching (so distillation labels are filtered too) and to student results online.
- **Cache versioning**: both Redis keys and DynamoDB items carry `model_version`, so old cache entries stop matching once the teacher version changes.
