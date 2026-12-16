"""Training data: chunked documents with their spans, BIO labels, SFT examples."""

import json

from redactor.format import SYSTEM_PROMPT
from redactor.schema import Doc, Span
from redactor.train.data import (
    bio_from_spans,
    chunk_doc,
    first_annotator,
    sft_examples,
    spans_from_bio,
)


def _doc(text, spans, **kw):
    return Doc(id=kw.get("id", "d"), text=text, lang="en", source="t", spans=spans,
               annotator=kw.get("annotator"))


def test_chunk_doc_keeps_spans_inside_each_chunk():
    words = [f"w{i}" for i in range(500)]
    words[10] = "Anna"
    words[400] = "Berg"
    text = " ".join(words)
    spans = [Span(start=text.index("Anna"), end=text.index("Anna") + 4, type="NAME", text="Anna"),
             Span(start=text.index("Berg"), end=text.index("Berg") + 4, type="NAME", text="Berg")]
    chunks = chunk_doc(_doc(text, spans), max_words=300, overlap=50)
    assert len(chunks) == 2
    for c in chunks:
        for s in c.spans:
            assert c.text[s.start:s.end] == s.text
    assert [s.text for s in chunks[0].spans] == ["Anna"]
    assert [s.text for s in chunks[1].spans] == ["Berg"]


def test_first_annotator_only():
    docs = [_doc("x", [], id="a", annotator="ann2"), _doc("x", [], id="a", annotator="ann1"),
            _doc("y", [], id="b", annotator="ann3")]
    assert [(d.id, d.annotator) for d in first_annotator(docs)] == [("a", "ann1"), ("b", "ann3")]


def test_bio_round_trip_with_subwords_and_special_tokens():
    text = "Anna Bergström lives in Ulm."
    spans = [Span(start=0, end=14, type="NAME", text="Anna Bergström"),
             Span(start=24, end=27, type="LOCATION", text="Ulm")]
    # (0, 0) = special token; "Bergström" split into two sub-tokens
    offsets = [(0, 0), (0, 4), (4, 10), (10, 14), (14, 20), (20, 23), (23, 27), (27, 28), (0, 0)]
    labels = bio_from_spans(offsets, spans)
    assert labels == [None, "B-NAME", "I-NAME", "I-NAME", "O", "O", "B-LOCATION", "O", None]
    back = spans_from_bio(offsets, labels, text)
    assert [(s.text, s.type) for s in back] == [("Anna Bergström", "NAME"), ("Ulm", "LOCATION")]


def test_spans_from_bio_tolerates_i_without_b():
    text = "Hi Ulm"
    spans = spans_from_bio([(0, 2), (2, 6)], ["O", "I-LOCATION"], text)
    assert [(s.text, s.type) for s in spans] == [("Ulm", "LOCATION")]  # leading space trimmed


def test_sft_examples_format_and_empty_cap():
    with_ent = [_doc("Anna came.", [Span(start=0, end=4, type="NAME", text="Anna")], id=f"e{i}")
                for i in range(8)]
    empty = [_doc("Nothing here.", [], id=f"n{i}") for i in range(10)]
    ex = sft_examples(with_ent + empty, max_empty_share=0.2, seed=0)
    assert len(ex) == 10  # 8 with entities + 2 empty (20 % of 10)
    first = ex[0]["messages"]
    assert [m["role"] for m in first] == ["system", "user", "assistant"]
    assert first[0]["content"] == SYSTEM_PROMPT
    assert json.loads(first[2]["content"])["entities"] is not None


def test_dpo_pairs_only_where_the_model_missed_gold():
    from redactor.train.data import dpo_pairs

    caught = _doc("Anna came.", [Span(start=0, end=4, type="NAME", text="Anna",
                                      identifier="DIRECT")], id="a")
    missed = _doc("Bob came.", [Span(start=0, end=3, type="NAME", text="Bob",
                                     identifier="DIRECT")], id="b")
    outputs = ['{"entities": [{"text": "Anna", "type": "NAME"}]}', '{"entities": []}']
    pairs = dpo_pairs([caught, missed], outputs)
    assert len(pairs) == 1
    p = pairs[0]
    assert [m["role"] for m in p["prompt"]] == ["system", "user"]
    assert p["prompt"][1]["content"] == "Bob came."
    assert "Bob" in p["chosen"][0]["content"] and p["rejected"][0]["content"] == '{"entities": []}'
