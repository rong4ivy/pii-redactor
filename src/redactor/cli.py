"""Command line: `redactor eval SYSTEM --split dev|test`."""

import datetime
import json
import time
from pathlib import Path

import typer

from redactor.data.tab import load_tab
from redactor.evaluate import score
from redactor.format import predict_many

app = typer.Typer(no_args_is_help=True)


def _load_env(path: Path = Path(".env")) -> None:
    """KEY=value lines from .env into the environment (existing variables win)."""
    import os

    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class _Nothing:
    """Reference system that redacts nothing (lower bound)."""

    def predict(self, docs):
        return [[] for _ in docs]


def get_system(name: str, base: str = "", adapter: str = ""):
    """Predictors by name; heavier systems are imported only when asked for."""
    if name == "none":
        return _Nothing()
    if name == "regex":
        from redactor.baselines.regex import RegexPredictor

        return RegexPredictor()
    if name == "api":
        from redactor.baselines.api import ApiPredictor

        return ApiPredictor()
    if name == "encoder":
        from redactor.baselines.encoder import EncoderPredictor

        return EncoderPredictor(adapter or "runs/encoder/final")
    if name == "llm":
        from redactor.llm import LlmPredictor

        return LlmPredictor(base, adapter or None)
    if name == "presidio":
        from redactor.baselines.presidio import PresidioPredictor

        return PresidioPredictor()
    raise typer.BadParameter(f"unknown system {name!r}")


@app.callback()
def main() -> None:
    """PII redactor tools."""


@app.command("eval")
def eval_(
    system: str,
    split: str = typer.Option("dev", "--split"),
    data: str = typer.Option("", "--data", help="TAB JSON (default: data/raw/tab/echr_SPLIT.json)"),
    out: str = typer.Option("", "--out"),
    yes: bool = typer.Option(False, "--yes", help="confirm the estimated API cost"),
    base: str = typer.Option("", "--base", help="llm: base model, e.g. Qwen/Qwen3-1.7B"),
    adapter: str = typer.Option("", "--adapter", help="llm: LoRA dir; encoder: model dir"),
    name: str = typer.Option("", "--name", help="label for the result file"),
) -> None:
    """Score a system on TAB: recall (direct/quasi), precision, leak rate, speed."""
    source = Path(data or f"data/raw/tab/echr_{split}.json")
    if source.suffix == ".jsonl":  # Doc per line, e.g. the German check set
        from redactor.data.german import load_german

        gold = load_german(source)
    else:
        gold = load_tab(source)
    if system == "api":
        from redactor.baselines.api import estimate_eur
        from redactor.chunks import chunk

        texts = [t for d in {d.id: d for d in gold}.values() for _, t in chunk(d.text)]
        typer.echo(f"{len(texts)} chunks: estimated cost up to EUR {estimate_eur(texts):.2f}")
        if not yes:
            typer.echo("Re-run with --yes to call the API.")
            raise typer.Exit(1)
        _load_env()
    predictor = get_system(system, base, adapter)
    unique = {d.id: d for d in gold}
    t0 = time.perf_counter()
    pred = predict_many(predictor, list(unique.values()))
    seconds = time.perf_counter() - t0
    result = score(gold, pred)
    label = name or system
    result.update(system=label, split=split, base=base or None, adapter=adapter or None,
                  docs_per_second=len(unique) / max(seconds, 1e-9),
                  dropped_spans=getattr(predictor, "dropped", 0),
                  failed_chunks=getattr(predictor, "errors", 0),
                  truncated_outputs=getattr(predictor, "truncated", 0))
    if hasattr(predictor, "usage"):
        from redactor.baselines.api import cost_eur

        result.update(usage=predictor.usage, cost_eur=cost_eur(predictor.usage))
    path = Path(out or f"runs/results/{datetime.date.today()}-{label}-{split}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=list) + "\n")
    with path.with_suffix(".preds.jsonl").open("w") as f:  # for error analysis
        for doc_id, spans in pred.items():
            f.write(json.dumps({"id": doc_id, "spans": [s.model_dump() for s in spans]}) + "\n")
    typer.echo(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in result.items() if k not in ("ci", "by_type")}))
