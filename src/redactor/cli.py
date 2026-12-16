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
) -> None:
    """Score a system on TAB: recall (direct/quasi), precision, leak rate, speed."""
    gold = load_tab(Path(data or f"data/raw/tab/echr_{split}.json"))
    predictor = get_system(system)
    unique = {d.id: d for d in gold}
    t0 = time.perf_counter()
    pred = {doc_id: predict_chunked(predictor, d) for doc_id, d in unique.items()}
    seconds = time.perf_counter() - t0
    result = score(gold, pred)
    result.update(system=system, split=split, docs_per_second=len(unique) / max(seconds, 1e-9),
                  dropped_spans=getattr(predictor, "dropped", 0))
    path = Path(out or f"runs/results/{datetime.date.today()}-{system}-{split}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=list) + "\n")
    typer.echo(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in result.items() if k not in ("ci", "by_type")}))
