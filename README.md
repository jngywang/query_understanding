# query_understanding

Query understanding for search. Two tasks:

| Task | What it does | Output |
|---|---|---|
| task1 | Spelling correction + segmentation + labeling (title / location / salary / others) | `{"corrected_query": str, "segments": [{"text": str, "label": str}]}` |
| task2 | Title expansion, restricted to two sources: (a) historical top-CVR titles for the same query (DynamoDB exact match), (b) internal taxonomy (OpenSearch embedding kNN) | `{"expanded_titles": [{"title": str, "source": "cvr"\|"taxonomy"}]}` |

Results are finally converted into Solr template must / should clauses by `inference/solr.py`.

## System flow

```
           ┌──────────── context (fetched once per query, shared by both task prompts) ────────────┐
 query ──▶ │ normalize ─▶ DynamoDB top_cvr (exact)   +   OpenSearch taxonomy (kNN)                 │
           └────────────────────────────────────────────────────────────────────────────────────────┘
① Storage    qu ingest cvr / taxonomy
② Teacher    gold labels ─▶ qu data sft ─▶ qu train sft (Llama3-8B-Instruct, QLoRA, task1/task2 in separate batches) ─▶ merge
③ Generate   many queries ─▶ qu generate (vLLM) ─▶ DynamoDB query_cache  +  teacher_outputs.jsonl
④ Distill    qu data distill (CVR context dropout) ─▶ qu train distill (1.5B / 0.6B) ─▶ qu eval to pick a model
⑤ Serve      query ─▶ Redis ─▶ DynamoDB cache ─▶ (miss) taxonomy-only context + student ─▶ Solr params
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
  prompts/*.j2                    ★ prompt templates (shared by training and inference)
src/qu/
  config.py  schemas.py           config / system-wide data structures
  common/normalize.py             ★ query normalization (= primary key of every table)
  infra/bootstrap.py              reads infra/schemas, idempotently creates tables and indices
  storage/                        cvr_store / taxonomy_store / cache_store (Redis L1 + DynamoDB L2)
  embedding.py                    encoder shared by taxonomy indexing and query retrieval
  context/retriever.py            fetch context once (batch / single, with / without CVR)
  prompts/builder.py              context -> chat messages
  data/                           ingest_cvr ★, ingest_taxonomy, build_sft, build_distill ★
  training/                       sampler (task-homogeneous batches), dataset (answer-only loss), trainer, logit_kd (reserved)
  generation/teacher_generate.py  teacher batch generation -> cache + distillation raw data
  inference/                      model_runner (HF/vLLM), pipeline, parser ★, service, solr ★
  eval/                           metrics ★ + evaluation entry point
  api/app.py                      FastAPI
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
make sft-data           # -> data/sft/{train,eval}.jsonl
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
make train-teacher merge-teacher
make generate distill-data train-student eval-student
make serve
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
- **Separate batches per task**: `TaskHomogeneousBatchSampler`; with `unit: step` the whole gradient-accumulation window is a single task. At inference both tasks still share one generation batch.
- **Student inputs match production**: on a cache miss production only queries OpenSearch, so distillation data drops the CVR context with probability `cvr_drop_prob`, and the label is the teacher's output under a CVR-free input (`generate --also-no-cvr`).
- **No hallucinated expansions**: `parser.parse_task2` keeps only titles present in the two candidate lists and corrects the source.
- **Cache versioning**: both Redis keys and DynamoDB items carry `model_version`, so old cache entries stop matching once the teacher version changes.
