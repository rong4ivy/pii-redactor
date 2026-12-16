"""Scores for redaction systems.

A gold mention counts as caught if at least 90 % of its characters are inside predicted spans.
  recall_direct / recall_quasi  caught share of DIRECT / QUASI mentions
  precision                     share of predicted characters inside some gold mention
  leak_rate                     share of documents with at least one DIRECT mention not caught
TAB has several annotators per document: every metric is computed per annotator over that
annotator's documents and then averaged. Spans without a TAB identifier type (ai4privacy, the
German check set) count as DIRECT. Intervals: bootstrap over documents (2,000 resamples, seed 0).
"""

import random
import statistics
from collections import defaultdict

from redactor.schema import Doc, Span

COVER = 0.9  # undefined metrics (e.g. no QUASI mentions) are None
METRICS = ("recall_direct", "recall_quasi", "precision", "leak_rate")


def _covered(start: int, end: int, chars: set[int]) -> bool:
    return sum(i in chars for i in range(start, end)) >= COVER * (end - start)


def doc_counts(doc: Doc, pred: list[Span]) -> dict:
    """Counts for one (document, annotator) pair."""
    pred_chars = {i for s in pred for i in range(s.start, s.end)}
    gold_chars = {i for s in doc.spans for i in range(s.start, s.end)}
    c = {"direct_total": 0, "direct_caught": 0, "quasi_total": 0, "quasi_caught": 0,
         "pred_chars": len(pred_chars), "pred_in_gold": len(pred_chars & gold_chars),
         "by_type": defaultdict(lambda: [0, 0])}
    for s in doc.spans:
        kind = "quasi" if s.identifier == "QUASI" else "direct"
        caught = _covered(s.start, s.end, pred_chars)
        c[f"{kind}_total"] += 1
        c[f"{kind}_caught"] += caught
        c["by_type"][s.type][0] += 1
        c["by_type"][s.type][1] += caught
    c["leak"] = c["direct_caught"] < c["direct_total"]
    return c


def _metrics(rows: list[tuple[str, str, dict]]) -> dict:
    """Per-annotator metrics averaged over annotators."""
    by_ann: dict[str, list[dict]] = defaultdict(list)
    for _, ann, c in rows:
        by_ann[ann].append(c)
    per = defaultdict(list)
    for cs in by_ann.values():
        tot = {k: sum(c[k] for c in cs) for k in ("direct_total", "direct_caught", "quasi_total",
                                                   "quasi_caught", "pred_chars", "pred_in_gold")}
        if tot["direct_total"]:
            per["recall_direct"].append(tot["direct_caught"] / tot["direct_total"])
        if tot["quasi_total"]:
            per["recall_quasi"].append(tot["quasi_caught"] / tot["quasi_total"])
        per["precision"].append(tot["pred_in_gold"] / tot["pred_chars"] if tot["pred_chars"]
                                else 1.0)
        per["leak_rate"].append(sum(c["leak"] for c in cs) / len(cs))
    return {m: statistics.fmean(per[m]) if per[m] else None for m in METRICS}


def score(gold: list[Doc], pred: dict[str, list[Span]], n_boot: int = 2000,
          seed: int = 0) -> dict:
    rows = [(d.id, d.annotator or "-", doc_counts(d, pred.get(d.id, []))) for d in gold]
    out = _metrics(rows)
    types: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for _, _, c in rows:
        for t, (n, k) in c["by_type"].items():
            types[t][0] += n
            types[t][1] += k
    out["by_type"] = {t: k / n for t, (n, k) in types.items() if n}
    ids = sorted({r[0] for r in rows})
    by_id: dict[str, list] = defaultdict(list)
    for r in rows:
        by_id[r[0]].append(r)
    rng = random.Random(seed)
    samples = defaultdict(list)
    for _ in range(n_boot):
        resampled = [r for i in rng.choices(ids, k=len(ids)) for r in by_id[i]]
        for m, v in _metrics(resampled).items():
            samples[m].append(v)
    out["ci"] = {}
    for m in METRICS:
        vals = sorted(v for v in samples[m] if v is not None)  # undefined in a resample
        out["ci"][m] = (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) \
            if vals else None
    out["documents"] = len(ids)
    return out
