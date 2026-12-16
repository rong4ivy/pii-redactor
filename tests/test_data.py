"""Loaders turn TAB and ai4privacy into the internal Doc/Span format."""

import json
from pathlib import Path

import pytest

from redactor.data.ai4privacy import load_ai4privacy
from redactor.data.tab import load_tab
from redactor.schema import AI4P_TYPE, TAB_TYPE, TYPES, Doc, Span, map_ai4p

FIX = Path(__file__).parent / "fixtures"


def test_types_are_fixed():
    assert TYPES == ("NAME", "LOCATION", "ORG", "DATE", "ID", "CONTACT", "DEMOGRAPHIC",
                     "NUMBER", "OTHER")
    assert set(TAB_TYPE.values()) <= set(TYPES) and set(AI4P_TYPE.values()) <= set(TYPES)


def test_tab_one_doc_per_annotator_and_only_masked_mentions():
    raw = json.load(open(FIX / "tab_sample.json"))
    docs = load_tab(FIX / "tab_sample.json")
    assert len(docs) == sum(len(d["annotations"]) for d in raw)
    assert {d.annotator for d in docs if d.id == raw[0]["doc_id"]} == set(raw[0]["annotations"])
    no_mask = {(m["start_offset"], m["end_offset"]) for d in raw for a in d["annotations"].values()
               for m in a["entity_mentions"] if m["identifier_type"] == "NO_MASK"}
    for doc in docs:
        assert doc.lang == "en" and doc.source == "tab"
        for s in doc.spans:
            assert s.identifier in ("DIRECT", "QUASI")
            assert doc.text[s.start:s.end] == s.text
            assert s.type in TYPES
    # NO_MASK mentions only appear where some annotator masked the same span
    masked = {(s.start, s.end) for d in docs for s in d.spans}
    assert no_mask - masked  # at least one NO_MASK span is never a target


def test_ai4privacy_language_filter_and_offsets():
    de = load_ai4privacy(FIX / "ai4p_sample.jsonl", {"de"}, limit=None)
    assert de and all(d.lang == "de" for d in de)
    both = load_ai4privacy(FIX / "ai4p_sample.jsonl", {"en", "de"}, limit=None)
    assert {d.lang for d in both} == {"en", "de"}
    for d in both:
        for s in d.spans:
            assert d.text[s.start:s.end] == s.text and s.type in TYPES


def test_ai4privacy_limit_is_deterministic():
    a = load_ai4privacy(FIX / "ai4p_sample.jsonl", {"en", "de", "fr"}, limit=3, seed=0)
    b = load_ai4privacy(FIX / "ai4p_sample.jsonl", {"en", "de", "fr"}, limit=3, seed=0)
    assert [d.id for d in a] == [d.id for d in b] and len(a) == 3


@pytest.mark.parametrize("label,expected", [
    ("GIVENNAME", "NAME"), ("SURNAME", "NAME"), ("STREET", "LOCATION"), ("ZIPCODE", "LOCATION"),
    ("EMAIL", "CONTACT"), ("TELEPHONENUM", "CONTACT"), ("PASSPORTNUM", "ID"),
    ("CREDITCARDNUMBER", "ID"), ("DATE", "DATE"), ("AGE", "DEMOGRAPHIC"), ("WEIRDLABEL", "OTHER"),
])
def test_ai4privacy_label_mapping(label, expected):
    assert map_ai4p(label) == expected


def test_span_offsets_with_umlauts():
    text = "Frau Jürgensen wohnt in der Straße „Am Hügel 3“."
    start = text.index("Jürgensen")
    span = Span(start=start, end=start + 9, type="NAME", text="Jürgensen")
    doc = Doc(id="x", text=text, lang="de", source="test", spans=[span])
    assert doc.text[span.start:span.end] == "Jürgensen"
