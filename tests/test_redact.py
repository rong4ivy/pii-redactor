"""Merging overlapping spans and replacing them with consistent placeholders."""

from redactor.redact import merge, redact
from redactor.schema import Span


def sp(text, s, typ="NAME"):
    i = text.index(s)
    return Span(start=i, end=i + len(s), type=typ, text=s)


def test_same_value_same_placeholder():
    text = "Anna Berg called. Later anna  berg wrote to Tom."
    spans = [sp(text, "Anna Berg"), Span(start=24, end=34, type="NAME", text="anna  berg"),
             sp(text, "Tom")]
    out, mapping = redact(text, spans)
    assert out == "[NAME_1] called. Later [NAME_1] wrote to [NAME_2]."
    assert mapping["[NAME_1]"] == "Anna Berg" and mapping["[NAME_2]"] == "Tom"


def test_nested_spans_merge_and_longer_wins():
    text = "Send it to Anna Berg, Hauptstr. 5, Ulm."
    addr = sp(text, "Anna Berg, Hauptstr. 5, Ulm", "LOCATION")
    merged = merge([sp(text, "Anna Berg"), addr, sp(text, "Ulm", "LOCATION")])
    assert merged == [addr]
    assert redact(text, merged)[0] == "Send it to [LOCATION_1]."


def test_partial_overlap_is_joined():
    a = Span(start=5, end=9, type="CONTACT", text="0171")
    b = Span(start=5, end=17, type="CONTACT", text="0171 1234567")
    c = Span(start=10, end=17, type="ID", text="1234567")
    assert [(m.start, m.end) for m in merge([a, c, b])] == [(5, 17)]


def test_text_that_looks_like_a_placeholder_is_left_alone():
    text = "Template: [NAME_1] and Jürgen Groß."
    out, mapping = redact(text, [sp(text, "Jürgen Groß")])
    assert out == "Template: [NAME_1] and [NAME_2]."  # never reuse a placeholder already present
    assert mapping == {"[NAME_2]": "Jürgen Groß"}


def test_no_spans_means_unchanged():
    assert redact("Nothing here.", []) == ("Nothing here.", {})
