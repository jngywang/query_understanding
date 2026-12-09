# End-to-end pipeline.
#   CPU:      just up infra onet taxonomy seed gen-input teacher-data      (teacher-data calls the labeler + judge LLMs: OPENAI_API_KEY + GEMINI_API_KEY)
#   CUDA GPU: just train-teacher merge-teacher eval-teacher generate student-data train-student eval-student
# `just` with no arguments lists all recipes.

export QU_ENV := env("QU_ENV", "local")

# project tools live in .venv; uv run uses it without activating (docker / uv are system-wide)
run := "uv run"

# O*NET release and where its files / the taxonomy built from them live
onet_version := "31_0"
onet_dir := "data/onet"
taxonomy_file := "data/taxonomy/onet_taxonomy.jsonl"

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

# IaC: create tables / RRF search pipeline / hybrid (BM25 + kNN) index (idempotent)
infra:
    {{run}} qu infra up
infra-down:
    {{run}} qu infra down

# newer release: just onet_version=31_1 onet   (version list: https://www.onetcenter.org/database.html)
# download O*NET (text) -> onet_dir (gitignored), keeping the three files onet-taxonomy reads
onet:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    curl -fSL -o "$tmp/onet.zip" "https://www.onetcenter.org/dl_files/database/db_{{onet_version}}_text.zip"
    mkdir -p "{{onet_dir}}"
    unzip -o -j "$tmp/onet.zip" "*/Occupation Data.txt" "*/Sample of Reported Titles.txt" "*/Alternate Titles.txt" -d "{{onet_dir}}"
    mv "{{onet_dir}}/Occupation Data.txt" "{{onet_dir}}/onet310.txt"
    echo "O*NET {{onet_version}} -> {{onet_dir}}"; ls -l "{{onet_dir}}"

# O*NET files in onet_dir -> flat taxonomy jsonl
taxonomy:
    {{run}} qu data onet-taxonomy --onet-dir {{onet_dir}} --out {{taxonomy_file}}

# load the taxonomy into OpenSearch (embeds each title)
seed:
    {{run}} qu ingest taxonomy {{taxonomy_file}}

# engagement csv -> queries parquet (local stand-in for the Iceberg/Spark export)
gen-input:
    {{run}} qu data engagement-csv-to-parquet data/sample/engagement.csv --out data/raw/generate_input.parquet

# sample N queries from the parquet -> labeler LLM -> LLM-as-judge -> teacher training data
teacher-data:
    {{run}} qu data teacher data/raw/generate_input.parquet --limit 1000 --out-dir data/teacher

# ---------------- Everything below needs a CUDA GPU (8B QLoRA: >= 24GB, e.g. A10G) ----------------

train-teacher:
    {{run}} accelerate launch -m qu.cli train teacher --config configs/teacher.yaml

# LoRA adapter + base model -> merged weights; base model and paths all come from the training yaml
merge-teacher:
    {{run}} qu train merge --config configs/teacher.yaml

# step 1: teacher vs the teacher eval split (full context)
eval-teacher:
    {{run}} qu eval teacher data/teacher/eval.jsonl

# teacher batch generation -> DynamoDB cache (high-frequency queries only) + student raw data
generate:
    {{run}} qu generate data/raw/generate_input.parquet --out data/student/teacher_outputs.jsonl

# teacher outputs -> LLM-as-judge -> student training data
student-data:
    {{run}} qu data student --teacher-out data/student/teacher_outputs.jsonl --out-dir data/student

train-student:
    {{run}} accelerate launch -m qu.cli train student --config configs/student.yaml

# step 2: student vs the same eval split, CVR removed (production cache-miss input)
eval-student:
    {{run}} qu eval student data/teacher/eval_no_cvr.jsonl

# ad-hoc eval: just eval <teacher|student> [eval_file] [model_path]
eval role data="data/teacher/eval.jsonl" model="":
    {{run}} qu eval {{role}} {{data}} --model-path "{{model}}"

test:
    {{run}} pytest -q

lint:
    {{run}} ruff check src tests
