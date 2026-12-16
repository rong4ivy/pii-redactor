"""Chunking, the JSON output format and locating model strings in the text."""

import json

from redactor.chunks import chunk
from redactor.format import SYSTEM_PROMPT, locate, predict_chunked, target_json
from redactor.schema import TYPES, Doc, Span


def test_system_prompt_names_every_type_and_the_json_shape():
    assert all(t in SYSTEM_PROMPT for t in TYPES) and '"entities"' in SYSTEM_PROMPT


def test_target_json_is_distinct_and_in_order():
    text = "Anna Berg met Anna Berg in Ulm."
    doc = Doc(id="d", text=text, lang="en", source="t", spans=[
        Span(start=0, end=9, type="NAME", text="Anna Berg"),
        Span(start=14, end=23, type="NAME", text="Anna Berg"),
        Span(start=27, end=30, type="LOCATION", text="Ulm")])
    assert json.loads(target_json(doc)) == {"entities": [{"text": "Anna Berg", "type": "NAME"},
                                                         {"text": "Ulm", "type": "LOCATION"}]}


def test_locate_finds_every_occurrence():
    text = "Call Anna Berg. Anna Berg will answer."
    spans, dropped = locate('{"entities": [{"text": "Anna Berg", "type": "NAME"}]}', text)
    assert [(s.start, s.end) for s in spans] == [(5, 14), (16, 25)] and dropped == 0


def test_locate_drops_invented_or_paraphrased_strings():
    text = "Mr Smith lives in Leeds."
    raw = json.dumps({"entities": [{"text": "John Smith", "type": "NAME"},
                                   {"text": "Leeds", "type": "LOCATION"},
                                   {"text": "x", "type": "SPACESHIP"}]})
    spans, dropped = locate(raw, text)
    assert [s.text for s in spans] == ["Leeds"] and dropped == 2


def test_locate_respects_word_boundaries():
    spans, _ = locate('{"entities": [{"text": "Ann", "type": "NAME"}]}', "Annual report by Ann.")
    assert [(s.start, s.end) for s in spans] == [(17, 20)]


def test_locate_tolerates_malformed_output():
    for raw in ("not json", "", '{"entities": "x"}', '{"other": []}', "[1, 2]",
                '{"entities": [{"text": 5, "type": "NAME"}]}'):
        spans, _ = locate(raw, "some text")
        assert spans == []


def test_locate_accepts_a_fenced_json_block():
    raw = 'Here you go:\n```json\n{"entities": [{"text": "Ulm", "type": "LOCATION"}]}\n```'
    spans, _ = locate(raw, "Born in Ulm.")
    assert [s.text for s in spans] == ["Ulm"]


def test_chunks_cover_the_text_with_overlap():
    text = " ".join(f"word{i}." for i in range(1000))
    chunks = chunk(text, max_words=350, overlap=50)
    assert len(chunks) >= 3
    for start, piece in chunks:
        assert text[start:start + len(piece)] == piece
    ends = [s + len(p) for s, p in chunks]
    assert ends[-1] == len(text)
    assert all(chunks[i + 1][0] < ends[i] for i in range(len(chunks) - 1))  # overlapping


def test_short_text_is_one_chunk():
    assert chunk("Short text.", 350, 50) == [(0, "Short text.")]


class _EveryOccurrence:
    """Predictor that marks every occurrence of one string, chunk by chunk."""

    def __init__(self, needle):
        self.needle = needle

    def predict(self, docs):
        out = []
        for d in docs:
            spans, i = [], d.text.find(self.needle)
            while i != -1:
                spans.append(Span(start=i, end=i + len(self.needle), type="NAME",
                                  text=self.needle))
                i = d.text.find(self.needle, i + 1)
            out.append(spans)
        return out


def test_mention_on_a_chunk_boundary_is_recovered():
    words = [f"w{i}" for i in range(400)]
    words[348:350] = ["Erika", "Mustermann"]  # crosses the 350-word cut, inside the overlap
    text = " ".join(words)
    spans = predict_chunked(_EveryOccurrence("Erika Mustermann"),
                            Doc(id="d", text=text, lang="de", source="t"), 350, 50)
    assert [text[s.start:s.end] for s in spans] == ["Erika Mustermann"]


class _Counting(_EveryOccurrence):
    max_words = 100

    def __init__(self, needle):
        super().__init__(needle)
        self.calls = 0
        self.sizes = []

    def predict(self, docs):
        self.calls += 1
        self.sizes += [len(d.text.split()) for d in docs]
        return super().predict(docs)


def test_predict_many_batches_all_chunks_and_uses_the_predictors_chunk_size():
    from redactor.format import predict_many

    text = " ".join(["Anna"] + [f"w{i}" for i in range(250)])
    docs = [Doc(id=f"d{i}", text=text, lang="en", source="t") for i in range(3)]
    p = _Counting("Anna")
    out = predict_many(p, docs)
    assert p.calls == 1 and max(p.sizes) <= 100
    assert all(len(out[d.id]) == 1 for d in docs)


def test_locate_salvages_entities_from_truncated_json():
    text = "Applications no. 1/00 and no. 2/00 were joined; Mr Smith complained."
    raw = ('{"entities": [{"text": "1/00", "type": "ID"}, {"text": "2/00", "type": "ID"}, '
           '{"text": "Mr Smi')  # output cut off by the token limit
    spans, _ = locate(raw, text)
    assert [s.text for s in spans] == ["1/00", "2/00"]
