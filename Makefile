# End-to-end pipeline. CPU: make up infra seed sft-data ; CUDA GPU: make train-teacher merge-teacher eval-teacher generate distill-data train-student eval-student
QU_ENV ?= local
export QU_ENV

.PHONY: install install-train up down infra infra-down seed sft-data train-teacher merge-teacher \
        generate distill-data train-student eval-teacher eval-student test lint

install:            ## local python CPU environment
	pip install -e ".[infer,dev]"

install-train:      ## CUDA GPU environment (training / vLLM)
	pip install -e ".[train,infer,dev]"

up:                 ## start dynamodb-local / redis / opensearch
	docker compose up -d
down:
	docker compose down

infra:              ## IaC: create tables / kNN index (idempotent)
	qu infra up
infra-down:
	qu infra down

seed:               ## load sample CVR + taxonomy
	qu ingest cvr data/sample/cvr_logs.jsonl
	qu ingest taxonomy data/sample/taxonomy.jsonl

sft-data:           ## gold labels -> teacher SFT data
	qu data sft --gold data/sample/gold.jsonl --out-dir data/sft

# ---------------- Everything below needs a CUDA GPU (8B QLoRA: >= 24GB, e.g. A10G) ----------------
train-teacher:
	accelerate launch -m qu.cli train sft --config configs/sft_teacher_8b.yaml
merge-teacher:
	qu train merge meta-llama/Meta-Llama-3-8B-Instruct outputs/teacher-8b-sft/final outputs/teacher-8b-sft/merged
eval-teacher:       ## step 1: teacher vs gold (full context)
	qu eval outputs/teacher-8b-sft/merged data/sft/eval.jsonl

generate:           ## teacher batch generation -> DynamoDB cache + distillation raw data
	qu generate data/sample/queries.jsonl --out data/distill/teacher_outputs.jsonl

distill-data:
	qu data distill --teacher-out data/distill/teacher_outputs.jsonl --out-dir data/distill

train-student:
	accelerate launch -m qu.cli train distill --config configs/distill_student.yaml

eval-student:       ## step 2: student vs the same gold, CVR removed (production cache-miss input)
	qu eval outputs/student-1.5b-distill/final data/sft/eval_no_cvr.jsonl

test:
	pytest -q
lint:
	ruff check src tests
