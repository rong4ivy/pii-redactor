"""Regex-only baseline: what pattern matching alone finds (formatted data, no names)."""

import re

from redactor.redact import merge
from redactor.schema import Doc, Span

MONTHS_EN = ("January|February|March|April|May|June|July|August|September|October|November|"
             "December")
MONTHS_DE = "Januar|Jänner|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|" \
            "Dezember"
MONTHS = f"(?:{MONTHS_EN}|{MONTHS_DE})"


def _iban_ok(s: str) -> bool:
    s = s.replace(" ", "")
    if not 15 <= len(s) <= 34:
        return False
    digits = "".join(str(int(c, 36)) for c in s[4:] + s[:4])
    return int(digits) % 97 == 1


def _luhn_ok(s: str) -> bool:
    digits = [int(c) for c in s if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def _ip_ok(s: str) -> bool:
    return all(int(p) <= 255 for p in s.split("."))


def _phone_ok(s: str) -> bool:
    return 7 <= sum(c.isdigit() for c in s) <= 15


# (pattern, type, validator) — order matters only for readability; overlaps are merged
PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "CONTACT", None),
    (re.compile(r"\b(?:https?://|www\.)[^\s<>\"]+[^\s<>\".,;:!?)]"), "CONTACT", None),
    (re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"), "CONTACT", _ip_ok),
    (re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"), "ID", _iban_ok),
    (re.compile(r"\b\d(?:[ -]?\d){12,18}\b"), "ID", _luhn_ok),
    (re.compile(r"(?<![\w+])\+\d{1,3}[ /-]?\(?\d{1,5}\)?(?:[ /-]?\d{2,8}){1,4}\b"), "CONTACT",
     _phone_ok),
    (re.compile(r"(?<![\w.])0\d{2,5}[ /-]?\d{3,8}(?:[ -]?\d{1,6})?\b"), "CONTACT", _phone_ok),
    (re.compile(r"(?<![\d.])\d{1,2}[./]\d{1,2}[./](?:\d{4}|\d{2})(?![\d.])"), "DATE", None),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), "DATE", None),
    (re.compile(rf"\b\d{{1,2}}\.? {MONTHS} \d{{4}}\b"), "DATE", None),
    (re.compile(rf"\b{MONTHS} \d{{1,2}}, \d{{4}}\b"), "DATE", None),
    (re.compile(r"\b\d{5} (?!(?:Euro|EUR|Dollar|Franken|Stück|Mal)\b)[A-ZÄÖÜ][a-zäöüß]+"
                r"(?:[- ][A-ZÄÖÜ][a-zäöüß]+)?\b"), "LOCATION", None),
]


IBAN_SHAPE = PATTERNS[3][0]


def find(text: str) -> list[Span]:
    # Text shaped like an IBAN is never read as a phone number or card number, even if its
    # checksum fails (then it is no IBAN either).
    blocked = [(m.start(), m.end()) for m in IBAN_SHAPE.finditer(text)]
    spans = []
    for pattern, typ, ok in PATTERNS:
        for m in pattern.finditer(text):
            inside = any(a <= m.start() and m.end() <= b for a, b in blocked)
            if (ok is None or ok(m.group())) and (typ == "ID" and pattern is IBAN_SHAPE
                                                  or not inside):
                spans.append(Span(start=m.start(), end=m.end(), type=typ, text=m.group()))
    return merge(spans)


class RegexPredictor:
    def predict(self, docs: list[Doc]) -> list[list[Span]]:
        return [find(d.text) for d in docs]
