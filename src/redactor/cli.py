"""Command line: `redactor eval SYSTEM --split dev|test`."""

import datetime
import json
import time
from pathlib import Path

import typer

from redactor.data.tab import load_tab
from redactor.evaluate import score
from redactor.format import predict_chunked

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


def get_system(name: str):
    """Predictors by name; heavier systems are imported only when asked for."""
    if name == "none":
        return _Nothing()
    if name == "regex":
        from redactor.baselines.regex import RegexPredictor

        return RegexPredictor()
    if name == "api":
        from redactor.baselines.api import ApiPredictor

        return ApiPredictor()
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
) -> None:
    """Score a system on TAB: recall (direct/quasi), precision, leak rate, speed."""
    gold = load_tab(Path(data or f"data/raw/tab/echr_{split}.json"))
    if system == "api":
        from redactor.baselines.api import estimate_eur
        from redactor.chunks import chunk

        texts = [t for d in {d.id: d for d in gold}.values() for _, t in chunk(d.text)]
        typer.echo(f"{len(texts)} chunks: estimated cost up to EUR {estimate_eur(texts):.2f}")
        if not yes:
            typer.echo("Re-run with --yes to call the API.")
            raise typer.Exit(1)
        _load_env()
    predictor = get_system(system)
    unique = {d.id: d for d in gold}
    t0 = time.perf_counter()
    pred = {doc_id: predict_chunked(predictor, d) for doc_id, d in unique.items()}
    seconds = time.perf_counter() - t0
    result = score(gold, pred)
    result.update(system=system, split=split, docs_per_second=len(unique) / max(seconds, 1e-9),
                  dropped_spans=getattr(predictor, "dropped", 0),
                  failed_chunks=getattr(predictor, "errors", 0))
    if hasattr(predictor, "usage"):
        from redactor.baselines.api import cost_eur

        result.update(usage=predictor.usage, cost_eur=cost_eur(predictor.usage))
    path = Path(out or f"runs/results/{datetime.date.today()}-{system}-{split}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=list) + "\n")
    typer.echo(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in result.items() if k not in ("ci", "by_type")}))
