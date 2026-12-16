"""German check set: synthetic texts whose spans are recorded while they are written."""

import re

from redactor.data.german import TEMPLATES, generate
from redactor.schema import TYPES


def test_spans_match_text_and_types():
    docs = generate(100, seed=0)
    assert len(docs) == 100 and all(d.lang == "de" and d.source == "german" for d in docs)
    for d in docs:
        assert d.spans
        for s in d.spans:
            assert d.text[s.start:s.end] == s.text and s.type in TYPES


def test_every_template_used_and_no_slot_residue():
    docs = generate(100, seed=0)
    assert {d.id.split("-")[0] for d in docs} == {f"t{i}" for i in range(len(TEMPLATES))}
    assert len(TEMPLATES) == 10
    for d in docs:
        assert not re.search(r"\{[a-z_]+\}", d.text)


def test_generation_is_reproducible():
    assert [d.text for d in generate(5, seed=1)] == [d.text for d in generate(5, seed=1)]
