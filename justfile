# End-to-end pipeline.
#   CPU:      just up infra taxonomy seed gen-input sft-data      (sft-data calls the labeler + judge LLMs: OPENAI_API_KEY)
#   CUDA GPU: just train-teacher merge-teacher eval-teacher generate distill-data train-student eval-student
# `just` with no arguments lists all recipes.

export QU_ENV := env("QU_ENV", "local")

# project tools live in .venv; uv run uses it without activating (docker / uv are system-wide)
run := "uv run"

default:
    @just --list --unsorted

# local python CPU environment (.venv, pinned by uv.lock)
install:
    uv sync --extra infer --extra dev
# CUDA GPU environment (training / vLLM)
install-train:
    uv sync --extra train --extra infer --extra dev

# start dynamodb-local / redis / opensearch
up:
    docker compose up -d

down:
    docker compose down

# IaC: create tables / kNN index (idempotent)
infra:
    {{run}} qu infra up

infra-down:
    {{run}} qu infra down

# O*NET database (text version, extracted into data/onet/) -> flat taxonomy jsonl
taxonomy:
    {{run}} qu data onet-taxonomy data/onet --out data/taxonomy/onet_taxonomy.jsonl

# load the taxonomy into OpenSearch (embeds each title)
seed:
    {{run}} qu ingest taxonomy data/taxonomy/onet_taxonomy.jsonl

# CVR csv -> queries-with-CVR parquet (local stand-in for the Iceberg/Spark export)
gen-input:
    {{run}} qu data cvr-csv-to-parquet data/sample/cvr.csv --out data/raw/generate_input.parquet

# sample N queries from the parquet -> labeler LLM -> LLM-as-judge -> teacher SFT data
sft-data:
    {{run}} qu data sft data/raw/generate_input.parquet --limit 1000 --out-dir data/sft

# ---------------- Everything below needs a CUDA GPU (8B QLoRA: >= 24GB, e.g. A10G) ----------------

train-teacher:
    {{run}} accelerate launch -m qu.cli train sft --config configs/sft_teacher_8b.yaml

# LoRA adapter + base model -> merged weights; base model and paths all come from the training yaml
merge-teacher:
    {{run}} qu train merge --config configs/sft_teacher_8b.yaml

# step 1: teacher vs the SFT eval split (full context)
eval-teacher:
    {{run}} qu eval teacher data/sft/eval.jsonl

# teacher batch generation -> DynamoDB cache + distillation raw data
generate:
    {{run}} qu generate data/raw/generate_input.parquet --out data/distill/teacher_outputs.jsonl

# teacher outputs -> LLM-as-judge -> student distillation data
distill-data:
    {{run}} qu data distill --teacher-out data/distill/teacher_outputs.jsonl --out-dir data/distill

train-student:
    {{run}} accelerate launch -m qu.cli train distill --config configs/distill_student.yaml

# step 2: student vs the same eval split, CVR removed (production cache-miss input)
eval-student:
    {{run}} qu eval student data/sft/eval_no_cvr.jsonl

# ad-hoc eval: just eval <teacher|student> [eval_file] [model_path]
eval role data="data/sft/eval.jsonl" model="":
    {{run}} qu eval {{role}} {{data}} --model-path "{{model}}"

test:
    {{run}} pytest -q

lint:
    {{run}} ruff check src tests
