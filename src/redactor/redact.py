"""Merge overlapping spans and replace them with consistent, typed placeholders."""

import re

from redactor.schema import Span

PLACEHOLDER = re.compile(r"\[([A-Z]+)_(\d+)\]")


def merge(spans: list[Span]) -> list[Span]:
    """Overlapping spans become one; the type of the longest original span wins."""
    out: list[Span] = []
    longest: list[Span] = []
    for s in sorted(spans, key=lambda s: (s.start, -(s.end - s.start))):
        if out and s.start < out[-1].end:
            cur = out[-1]
            if s.end > cur.end:
                text = cur.text + s.text[cur.end - s.start:]
                if s.end - s.start > longest[-1].end - longest[-1].start:
                    longest[-1] = s
                out[-1] = cur.model_copy(update={"end": s.end, "text": text,
                                                 "type": longest[-1].type})
        else:
            out.append(s)
            longest.append(s)
    return out


def _key(value: str) -> str:
    return " ".join(value.casefold().split())


def redact(text: str, spans: list[Span]) -> tuple[str, dict[str, str]]:
    """Replace spans with `[TYPE_n]`; the same value (ignoring case and spacing) gets the same
    placeholder within the text. Numbers already present in the text are never reused."""
    used: dict[str, int] = {}
    for m in PLACEHOLDER.finditer(text):
        used[m.group(1)] = max(used.get(m.group(1), 0), int(m.group(2)))
    names: dict[tuple[str, str], str] = {}
    mapping: dict[str, str] = {}
    for s in merge(spans):
        key = (s.type, _key(s.text))
        if key not in names:
            used[s.type] = used.get(s.type, 0) + 1
            names[key] = f"[{s.type}_{used[s.type]}]"
            mapping[names[key]] = s.text
    out = text
    for s in sorted(merge(spans), key=lambda s: -s.start):
        out = out[:s.start] + names[(s.type, _key(s.text))] + out[s.end:]
    return out, mapping


EDGE = "()[]{}<>,;:.!?\"'„“”‘’ "


def tidy(text: str, spans: list[Span]) -> list[Span]:
    """For output, not for scoring: trim brackets and punctuation at span edges, and join
    neighbouring spans of the same type separated only by whitespace ("Anna" + "Berg")."""
    trimmed = []
    for s in spans:
        a, b = s.start, s.end
        while a < b and text[a] in EDGE:
            a += 1
        while b > a and text[b - 1] in EDGE:
            b -= 1
        if a < b:
            trimmed.append(s.model_copy(update={"start": a, "end": b, "text": text[a:b]}))
    out: list[Span] = []
    for s in sorted(merge(trimmed), key=lambda s: s.start):
        if out and out[-1].type == s.type and text[out[-1].end:s.start].isspace():
            out[-1] = out[-1].model_copy(update={"end": s.end, "text": text[out[-1].start:s.end]})
        else:
            out.append(s)
    return out
