"""Unified CLI entry point: every step of the pipeline is a subcommand.  `qu --help`"""

from __future__ import annotations

import json
import logging

import typer

from qu.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = typer.Typer(no_args_is_help=True, add_completion=False)
infra_app = typer.Typer(help="IaC for storage (DynamoDB tables, OpenSearch RRF pipeline + hybrid index)")
ingest_app = typer.Typer(help="Load data: taxonomy -> OpenSearch")
data_app = typer.Typer(help="Build training data")
train_app = typer.Typer(help="Training (CUDA GPU)")
app.add_typer(infra_app, name="infra")
app.add_typer(ingest_app, name="ingest")
app.add_typer(data_app, name="data")
app.add_typer(train_app, name="train")


# ---------- 1. infra ----------
@infra_app.command("up")
def infra_up(recreate_index: bool = False):
    from qu import infra
    infra.up(get_settings(), recreate_index=recreate_index)


@infra_app.command("down")
def infra_down():
    from qu import infra
    infra.down(get_settings())


# ---------- 2. ingest ----------
@ingest_app.command("taxonomy")
def ingest_taxonomy(path: str):
    from qu.data import ingest_taxonomy as m
    typer.echo(f"titles indexed: {m.run(get_settings(), path)}")


# ---------- 3. data ----------
@data_app.command("onet-taxonomy")
def data_onet_taxonomy(onet_dir: str = "data/onet", out: str = "data/taxonomy/onet_taxonomy.jsonl"):
    """O*NET database (text, extracted) -> flat taxonomy jsonl for `qu ingest taxonomy`"""
    from qu.data import onet_taxonomy
    typer.echo(onet_taxonomy.run(onet_dir, out))


@data_app.command("engagement-csv-to-parquet")
def data_engagement_csv_to_parquet(csv_path: str, out: str = "data/raw/generate_input.parquet"):
    """engagement csv (one row per query: own occupation + up to 3 CVR occupations) -> queries parquet"""
    from qu.data import engagement_csv_to_parquet
    typer.echo(engagement_csv_to_parquet.run(csv_path, out))


@data_app.command("teacher")
def data_teacher(input: str, limit: int = 1000, out_dir: str = "data/teacher", eval_ratio: float = 0.05, seed: int = 42,
                 cvr_drop_prob: float = 0.3):
    """queries-with-CVR parquet -> sample -> labeler LLM -> judge -> teacher training jsonl (train / eval / eval_no_cvr)"""
    from qu.data import build_teacher
    typer.echo(build_teacher.run(get_settings(), input, out_dir, limit=limit, eval_ratio=eval_ratio, seed=seed,
                                 cvr_drop_prob=cvr_drop_prob))


@data_app.command("student")
def data_student(teacher_out: str = "data/student/teacher_outputs.jsonl", out_dir: str = "data/student",
                 exclude: str = "data/teacher/eval.jsonl", judge: bool = True,
                 limit: int = 50_000):
    """teacher outputs -> judge -> student training jsonl (skips queries in the teacher eval split)"""
    from qu.data import build_student
    typer.echo(build_student.run(get_settings(), teacher_out, out_dir, exclude_path=exclude,
                                 judge=judge, limit=limit))


# ---------- 4. train ----------
@train_app.command("teacher")
def train_teacher(config: str = "configs/teacher.yaml"):
    from qu.training.trainer import train
    typer.echo(train(config, model_key="teacher_model"))


@train_app.command("student")
def train_student(config: str = "configs/student.yaml"):
    from qu.training.trainer import train
    typer.echo(train(config, model_key="student_model"))


@train_app.command("merge")
def train_merge(config: str = "configs/teacher.yaml"):
    """Merge the LoRA adapter (<output_dir>/final) into the base model -> <output_dir>/merged; all from the training yaml"""
    from qu.training.trainer import merge_lora, read_train_config
    t = read_train_config(config)
    if not t.lora:
        raise typer.BadParameter(f"{config} is a full fine-tune (lora.enabled false): nothing to merge")
    typer.echo(merge_lora(t.base_model, t.final_dir, t.merged_dir))


# ---------- 5. teacher offline batch inference -> cache + student raw data ----------
@app.command("generate")
def generate(input: str, out: str = "data/student/teacher_outputs.jsonl", batch_size: int = 256,
             write_cache: bool = True):
    """teacher (models.teacher) over the queries-with-CVR parquet -> DynamoDB cache (high-frequency only) + student raw data"""
    from qu.inference import batch_teacher
    n = batch_teacher.run(get_settings(), input, out, batch_size, write_cache)
    typer.echo(f"generated: {n}")


# ---------- 6. eval ----------
@app.command("eval")
def evaluate(role: str, eval_file: str, model_path: str = "", guardrail: bool = True):
    """Model (teacher | student, from config) vs the teacher eval split reference; raw + guarded metrics.
    teacher: data/teacher/eval.jsonl, student: data/teacher/eval_no_cvr.jsonl. --model-path overrides the configured path."""
    if role not in ("teacher", "student"):
        raise typer.BadParameter("role must be teacher or student")
    from qu.eval import evaluate as m
    typer.echo(json.dumps(m.run(role, eval_file, model_path or None, guardrail=guardrail), indent=2))


# ---------- 7. inference ----------
@app.command("query")
def query(q: str, no_model: bool = False):
    """normalize -> cache -> (miss) context + student + guardrail; prints the result JSON"""
    from qu.inference.service import QUService
    r = QUService(get_settings(), load_model=not no_model).understand(q)
    out = r.model_dump(mode="json")
    typer.echo(json.dumps(out, indent=2, ensure_ascii=False))


@app.command("context")
def context(q: str):
    """Debug context retrieval (taxonomy hybrid BM25 + kNN, no CVR as on a production cache miss) and the rendered prompt"""
    from qu.context import ContextRetriever
    from qu.prompt import PromptBuilder
    s = get_settings()
    ctx = ContextRetriever(s).get(q)
    typer.echo(ctx.model_dump_json(indent=2))
    for m in PromptBuilder(s).prompt(ctx):
        typer.echo(f"\n===== {m.role} =====\n{m.content}")



if __name__ == "__main__":
    app()
