# query_understanding

Query understanding for job search. One model call per query does spelling correction, segmentation/labeling and
title expansion together, written as TypeScript-style calls:

```ts
// prompt (user): nurse job $50/h; Atlanta, GA
title("nurse");
title_expansion(["registered nurse", "licensed practical nurse"]);
salary({ amount: 50, currency: "USD", unit: "hour" });
location("Atlanta, GA");
```

- Each `title()` is immediately followed by its `title_expansion()`, so the expansion is written already seeing the title.
- `location` is labeled whether it comes after `;` or is written inside the query (`data scientst in seattle`); the gold set has both.
- The prompt also carries context fetched once per query: (a) historical top-CVR titles for the same query (DynamoDB exact match),
  (b) internal taxonomy titles (OpenSearch embedding kNN). In production a cache miss has no CVR, so the context is taxonomy-only.
- **Guardrail** (after parsing; used in teacher generation, eval and production): each expansion is embedded and compared with its title;
  expansions with cosine similarity below `guardrail.threshold` are dropped.

Production entry: `QUService.understand(query)` (`inference/service.py`) returns a `QUResult` whose `output` is
`{"titles": [{"title", "expansions"}], "salary": [...], "location": [...]}` (JSON via `model_dump`); `qu query "<q>"` prints it.
How it is exposed (service / RPC) and how it maps to search-engine queries are left to the serving side / downstream.

## System flow

```
           ┌──────────── context (fetched once per query, rendered into the prompt) ───────────────┐
 query ──▶ │ normalize ─▶ DynamoDB top_cvr (exact)   +   OpenSearch taxonomy (kNN)                 │
           └────────────────────────────────────────────────────────────────────────────────────────┘
① Storage    qu ingest cvr / taxonomy
② Teacher    gold prompt/completion ─▶ qu data sft ─▶ qu train sft (Llama3-8B-Instruct, QLoRA) ─▶ merge ─▶ eval vs gold
③ Generate   many queries ─▶ qu generate (vLLM + guardrail) ─▶ DynamoDB query_cache  +  teacher_outputs.jsonl
④ Distill    qu data distill (CVR context dropout) ─▶ qu train distill (1.5B / 0.6B) ─▶ eval vs the same gold (no CVR)
⑤ Inference  QUService: query ─▶ normalize ─▶ Redis ─▶ DynamoDB cache ─▶ (miss) taxonomy-only context + student ─▶ parse + guardrail
```

## Layout

```
docker-compose.yml          local dynamodb-local / redis / opensearch (+dashboards)
infra/
  schemas/                  ★ declarative IaC: DynamoDB tables, OpenSearch kNN index mapping
  terraform/                AWS: DynamoDB tables + managed OpenSearch domain + IAM for the g5; applied by CI, state in S3
  scripts/setup_aws.sh      AWS: create the OpenSearch kNN index on the managed domain (no python, no docker)
configs/
  base.yaml local.yaml aws.yaml   runtime config (selected by QU_ENV, overridable with QU__A__B=x)
  sft_teacher_8b.yaml             teacher SFT hyperparameters
  distill_student.yaml            student distillation hyperparameters
  prompts/*.j2                    ★ prompt template system.j2 + qu.j2 (shared by training and inference)
src/qu/
  config.py  schemas.py           config / system-wide data structures
  common/normalize.py             ★ query normalization (= primary key of every table)
  infra/bootstrap.py              reads infra/schemas, idempotently creates tables and indices
  storage/                        cvr_store / taxonomy_store / cache_store (Redis L1 + DynamoDB L2)
  embedding.py                    encoder shared by taxonomy indexing and query retrieval
  context/retriever.py            fetch context once (batch / single, with / without CVR)
  prompts/builder.py              context -> chat messages
  data/                           ingest_cvr ★, ingest_taxonomy, build_sft, build_distill ★
  training/                       dataset (completion-only loss), trainer (shared by SFT and distill), logit_kd (reserved)
  generation/teacher_generate.py  teacher batch generation -> cache + distillation raw data
  output/                         parser ★ (TS calls <-> QUOutput), guardrail ★ -- shared by generation, eval and inference
  inference/                      model_runner (HF/vLLM), pipeline, service (= production entry point)
  eval/                           metrics ★ + evaluation entry point (any model vs gold; raw + guarded)
  cli.py                          CLI entry point for every step
data/sample/                      small samples to run the pipeline end to end
```

## Run locally

```bash
cp .env.example .env
make install            # Python >= 3.10
make up                 # docker: dynamodb-local:8000 redis:6379 opensearch:9200
make infra              # create tables / index
make seed               # load sample CVR + taxonomy
qu context "senoir java developr nyc"   # inspect the context and rendered prompts
make sft-data           # -> data/sft/{train,eval,eval_no_cvr}.jsonl
make test
```

## On g5

DynamoDB tables, the managed OpenSearch domain (Amazon OpenSearch Service, SigV4/IAM auth) and the g5's IAM role
are managed by Terraform, applied by CI (`.github/workflows/terraform.yml`): PRs touching `infra/terraform/` show a
plan, merging to main applies it. The g5 itself is launched by hand. No docker services run on AWS; Redis (L1 cache)
is not provisioned there yet, so the cache falls back to DynamoDB.

After the first apply, put `terraform output opensearch_url` into `configs/aws.yaml` (`storage.opensearch_url`).

```bash
# 1. launch a g5 (Deep Learning OSS Nvidia Driver AMI, Ubuntu 22.04) with the instance profile from terraform output
#    gpu_instance_profile (qu-prod-gpu-profile); console, or:
aws ec2 run-instances --image-id <dlami-id> --instance-type g5.2xlarge --key-name <key> \
  --iam-instance-profile Name=qu-prod-gpu-profile --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=300,VolumeType=gp3}'
# 2. on the instance:
git clone <repo> && cd query_understanding
export QU_ENV=aws                        # every make/qu step below uses configs/aws.yaml (Makefile defaults to local)
bash infra/scripts/setup_aws.sh          # kNN index on the managed domain (re-runnable)
make install-train
make seed sft-data
make train-teacher merge-teacher eval-teacher
make generate distill-data train-student eval-student
qu query "nurse job $50/h; Atlanta, GA"
```

### One-time AWS setup (create by hand, once per account)

Not created by Terraform. Names are referenced by the code; if a bucket name is taken (S3 names are global),
pick another and update the file listed.

| What | Name | Referenced in |
|------|------|---------------|
| S3 bucket: Terraform state (enable versioning) | `qu-tfstate` | `infra/terraform/main.tf` backend `bucket` |
| S3 bucket: checkpoints / datasets | `qu-artifacts` | `infra/terraform/variables.tf` `artifact_bucket` |
| IAM OIDC identity provider for GitHub Actions | `token.actions.githubusercontent.com` (audience `sts.amazonaws.com`) | `.github/workflows/terraform.yml` |
| IAM role CI assumes (trust: the OIDC provider, this repo's `main` + pull requests; permissions: DynamoDB, OpenSearch Service, IAM roles/instance profiles `qu-*`, S3 `qu-tfstate`) | `qu-terraform-ci` | `.github/workflows/terraform.yml` |
| GitHub repo secret = ARN of the role above | `AWS_TERRAFORM_ROLE_ARN` | `.github/workflows/terraform.yml` |

## Design notes

- **One prompt definition**: SFT, teacher generation, student distillation and online inference all go through `PromptBuilder`, avoiding train/serve skew.
- **Two-step eval, both against gold**: `make eval-teacher` (teacher on `data/sft/eval.jsonl`, full context), then `make eval-student` (student on `data/sft/eval_no_cvr.jsonl`: same gold, CVR removed). Gold eval queries are excluded from distillation data.
- **Student inputs match production**: on a cache miss production only queries OpenSearch, so distillation data drops the CVR context with probability `cvr_drop_prob`, and the label is the teacher's output under a CVR-free input (`generate --also-no-cvr`).
- **Guardrail on expansions**: `inference/guardrail.py` drops expansions whose embedding similarity to their title is below the threshold; applied to teacher results before caching (so distillation labels are filtered too) and to student results online.
- **Cache versioning**: both Redis keys and DynamoDB items carry `model_version`, so old cache entries stop matching once the teacher version changes.
