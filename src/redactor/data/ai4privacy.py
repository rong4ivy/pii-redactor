"""ai4privacy open-pii-masking-500k (CC BY 4.0): synthetic texts with typed spans."""

import json
import random
from pathlib import Path

from redactor.schema import Doc, Span, map_ai4p


def _rows(path: Path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        yield from pq.read_table(path, columns=["uid", "language", "source_text",
                                                "privacy_mask"]).to_pylist()
    else:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def load_ai4privacy(path: Path, langs: set[str], limit: int | None,
                    seed: int = 0) -> list[Doc]:
    """Rows in the given languages (a parquet file, a JSONL file, or a directory of them);
    `limit` takes a seeded random sample."""
    path = Path(path)
    files = sorted(path.glob("*.parquet")) + sorted(path.glob("*.jsonl")) if path.is_dir() \
        else [path]
    docs = []
    for file in files:
        for r in _rows(file):
            if r["language"] not in langs:
                continue
            text = r["source_text"]
            spans = [Span(start=m["start"], end=m["end"], type=map_ai4p(m["label"]),
                          text=text[m["start"]:m["end"]]) for m in r["privacy_mask"]]
            docs.append(Doc(id=str(r["uid"]), text=text, lang=r["language"], source="ai4privacy",
                            spans=spans))
    if limit is not None and limit < len(docs):
        docs = random.Random(seed).sample(docs, limit)
    return docs
