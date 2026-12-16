"""Evaluation: coverage-based recall, precision, leak rate, per-annotator averaging, bootstrap."""

import pytest

from redactor.evaluate import doc_counts, score
from redactor.schema import Doc, Span

TEXT = "Anna Berg (born 1970) lives in Ulm and works at Bosch."


def sp(s, typ="NAME", ident="DIRECT"):
    i = TEXT.index(s)
    return Span(start=i, end=i + len(s), type=typ, text=s, identifier=ident)


def gold(spans, annotator="a1", doc_id="d1"):
    return Doc(id=doc_id, text=TEXT, lang="en", source="tab", spans=spans, annotator=annotator)


def test_full_and_partial_coverage():
    g = gold([sp("Anna Berg"), sp("Ulm", "LOCATION", "QUASI")])
    # "Anna Ber" covers 8/9 = 89% < 90% -> missed; Ulm covered
    pred = {"d1": [Span(start=0, end=8, type="NAME", text="Anna Ber"), sp("Ulm", "LOCATION")]}
    m = score([g], pred)
    assert m["recall_direct"] == 0.0 and m["recall_quasi"] == 1.0
    assert m["leak_rate"] == 1.0


def test_precision_counts_predicted_characters_inside_gold():
    g = gold([sp("Anna Berg")])
    pred = {"d1": [sp("Anna Berg"), sp("Bosch", "ORG")]}  # 9 of 14 predicted chars are gold
    assert score([g], pred)["precision"] == pytest.approx(9 / 14)


def test_annotators_are_averaged():
    a1 = gold([sp("Anna Berg")], "a1")
    a2 = gold([sp("Anna Berg"), sp("Bosch", "ORG")], "a2")
    pred = {"d1": [sp("Anna Berg")]}
    m = score([a1, a2], pred)
    assert m["recall_direct"] == pytest.approx((1.0 + 0.5) / 2)
    assert m["leak_rate"] == pytest.approx((0.0 + 1.0) / 2)


def test_spans_without_tab_label_count_as_direct():
    g = Doc(id="x", text=TEXT, lang="de", source="german",
            spans=[Span(start=0, end=9, type="NAME", text="Anna Berg")])
    assert doc_counts(g, [])["direct_total"] == 1


def test_no_prediction_means_everything_leaks_and_precision_is_undefined_as_one():
    m = score([gold([sp("Anna Berg")])], {})
    assert m["recall_direct"] == 0.0 and m["leak_rate"] == 1.0 and m["precision"] == 1.0


def test_by_type_recall():
    g = gold([sp("Anna Berg"), sp("Ulm", "LOCATION", "QUASI")])
    m = score([g], {"d1": [sp("Ulm", "LOCATION")]})
    assert m["by_type"] == {"NAME": 0.0, "LOCATION": 1.0}


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    docs = [gold([sp("Anna Berg")], doc_id=f"d{i}") for i in range(20)]
    pred = {f"d{i}": [sp("Anna Berg")] for i in range(0, 20, 2)}  # half the documents caught
    a, b = score(docs, pred), score(docs, pred)
    assert a["ci"] == b["ci"]
    lo, hi = a["ci"]["recall_direct"]
    assert lo <= a["recall_direct"] == 0.5 <= hi


def test_cli_eval_writes_results(tmp_path):
    import json
    from pathlib import Path

    from typer.testing import CliRunner

    from redactor.cli import app

    fixture = Path(__file__).parent / "fixtures" / "tab_sample.json"
    out = tmp_path / "r.json"
    res = CliRunner().invoke(app, ["eval", "none", "--data", str(fixture), "--out", str(out)])
    assert res.exit_code == 0, res.output
    r = json.loads(out.read_text())
    assert r["system"] == "none" and r["documents"] == 3
    assert r["recall_direct"] == 0.0 and r["docs_per_second"] > 0
    preds = [json.loads(line) for line in out.with_suffix(".preds.jsonl").read_text().splitlines()]
    assert len(preds) == 3 and all(p["spans"] == [] for p in preds)


def test_cli_eval_on_the_german_check_set(tmp_path):
    import json
    from pathlib import Path

    from typer.testing import CliRunner

    from redactor.cli import app

    german = Path(__file__).parents[1] / "data" / "german_check.jsonl"
    out = tmp_path / "g.json"
    res = CliRunner().invoke(app, ["eval", "regex", "--data", str(german), "--out", str(out)])
    assert res.exit_code == 0, res.output
    r = json.loads(out.read_text())
    assert r["documents"] == 100 and 0 < r["recall_direct"] < 1
