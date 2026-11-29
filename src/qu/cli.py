"""Unified CLI entry point: every step of the pipeline is a subcommand.  `qu --help`"""

from __future__ import annotations

import json
import logging

import typer

from qu.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = typer.Typer(no_args_is_help=True, add_completion=False)
infra_app = typer.Typer(help="IaC for local/remote storage (DynamoDB tables, OpenSearch kNN index)")
ingest_app = typer.Typer(help="Load data: CVR -> DynamoDB, taxonomy -> OpenSearch")
data_app = typer.Typer(help="Build training data")
train_app = typer.Typer(help="Training (g5)")
app.add_typer(infra_app, name="infra")
app.add_typer(ingest_app, name="ingest")
app.add_typer(data_app, name="data")
app.add_typer(train_app, name="train")


# ---------- 1. infra ----------
@infra_app.command("up")
def infra_up(recreate_index: bool = False):
    from qu.infra import bootstrap
    bootstrap.up(get_settings(), recreate_index=recreate_index)


@infra_app.command("down")
def infra_down():
    from qu.infra import bootstrap
    bootstrap.down(get_settings())


# ---------- 2. ingest ----------
@ingest_app.command("cvr")
def ingest_cvr(path: str):
    from qu.data import ingest_cvr as m
    typer.echo(f"queries written: {m.run(get_settings(), path)}")


@ingest_app.command("taxonomy")
def ingest_taxonomy(path: str):
    from qu.data import ingest_taxonomy as m
    typer.echo(f"titles indexed: {m.run(get_settings(), path)}")


# ---------- 3. data ----------
@data_app.command("sft")
def data_sft(task1: str = typer.Option(None), task2: str = typer.Option(None), out_dir: str = "data/sft",
             eval_ratio: float = 0.05):
    """gold labels + context -> teacher SFT jsonl"""
    from qu.data import build_sft
    typer.echo(build_sft.run(get_settings(), task1, task2, out_dir, eval_ratio))


@data_app.command("distill")
def data_distill(teacher_out: str = "data/distill/teacher_outputs.jsonl", out_dir: str = "data/distill",
                 cvr_drop_prob: float = 0.7):
    """teacher outputs -> student distillation jsonl"""
    from qu.data import build_distill
    typer.echo(build_distill.run(get_settings(), teacher_out, out_dir, cvr_drop_prob))


# ---------- 4. train ----------
@train_app.command("sft")
def train_sft(config: str = "configs/sft_teacher_8b.yaml"):
    from qu.training.trainer import train
    typer.echo(train(config, model_key="base_model"))


@train_app.command("distill")
def train_distill(config: str = "configs/distill_student.yaml"):
    from qu.training.trainer import train
    typer.echo(train(config, model_key="student_model"))


@train_app.command("merge")
def train_merge(base_model: str, adapter_dir: str, out_dir: str):
    from qu.training.trainer import merge_lora
    typer.echo(merge_lora(base_model, adapter_dir, out_dir))


# ---------- 5. teacher batch generation -> cache + distillation raw data ----------
@app.command("generate")
def generate(queries: str, out: str = "data/distill/teacher_outputs.jsonl", batch_size: int = 512,
             also_no_cvr: bool = True, write_cache: bool = True, backend: str = "vllm"):
    from qu.generation import teacher_generate
    n = teacher_generate.run(get_settings(), queries, out, batch_size, also_no_cvr, write_cache, backend)
    typer.echo(f"generated: {n}")


# ---------- 6. eval ----------
@app.command("eval")
def evaluate(model_path: str, eval_file: str, backend: str = "vllm"):
    from qu.eval import evaluate as m
    typer.echo(json.dumps(m.run(model_path, eval_file, backend), indent=2))


# ---------- 7. serving ----------
@app.command("query")
def query(q: str, no_model: bool = False, solr: bool = False):
    """Debug a single query: cache -> student"""
    from qu.inference.service import QUService
    from qu.inference.solr import to_solr_params
    r = QUService(get_settings(), load_model=not no_model).understand(q)
    out = r.model_dump(mode="json")
    if solr:
        out["solr"] = to_solr_params(r)
    typer.echo(json.dumps(out, indent=2, ensure_ascii=False))


@app.command("context")
def context(q: str, no_cvr: bool = False):
    """Debug context retrieval (CVR + taxonomy kNN) and the rendered prompts"""
    from qu.context import ContextRetriever
    from qu.prompts import PromptBuilder
    from qu.schemas import TaskName
    s = get_settings()
    ctx = ContextRetriever(s, use_cvr=not no_cvr).get(q)
    b = PromptBuilder(s)
    typer.echo(ctx.model_dump_json(indent=2))
    for t in TaskName:
        typer.echo(f"\n===== {t.value} =====\n{b.user_prompt(t, ctx)}")


@app.command("serve")
def serve(host: str = "0.0.0.0", port: int = 8080):
    import uvicorn
    uvicorn.run("qu.api.app:app", host=host, port=port)


if __name__ == "__main__":
    app()
