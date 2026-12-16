"""The redaction service: consistent placeholders, size limit, safe failure."""

from fastapi.testclient import TestClient

from redactor.api import MAX_BYTES, create_app
from redactor.schema import Span


class FakeModel:
    max_words = 350

    def predict(self, docs):
        out = []
        for d in docs:
            spans, i = [], d.text.find("Anna Berg")
            while i != -1:
                spans.append(Span(start=i, end=i + 9, type="NAME", text="Anna Berg"))
                i = d.text.find("Anna Berg", i + 1)
            out.append(spans)
        return out


class Broken:
    def predict(self, docs):
        raise RuntimeError("model crashed")


def test_redacts_with_consistent_placeholders():
    c = TestClient(create_app(FakeModel()))
    r = c.post("/redact", json={"text": "Anna Berg wrote. Later Anna Berg called."})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "[NAME_1] wrote. Later [NAME_1] called."
    assert body["placeholders"] == {"[NAME_1]": "Anna Berg"}
    assert body["entities"][0]["type"] == "NAME"


def test_rejects_large_bodies():
    c = TestClient(create_app(FakeModel()))
    r = c.post("/redact", json={"text": "x" * (MAX_BYTES + 1)})
    assert r.status_code == 413


def test_backend_failure_never_returns_the_original_text():
    c = TestClient(create_app(Broken()))
    r = c.post("/redact", json={"text": "Anna Berg wrote."})
    assert r.status_code == 503 and "Anna Berg" not in r.text


def test_health():
    assert TestClient(create_app(FakeModel())).get("/health").json() == {"status": "ok"}


class TokenModel:
    """Marks first and last name separately and glues a bracket to a phone number,
    like the real encoder does."""

    def predict(self, docs):
        out = []
        for d in docs:
            t = d.text
            out.append([Span(start=0, end=4, type="NAME", text=t[0:4]),
                        Span(start=5, end=9, type="NAME", text=t[5:9]),
                        Span(start=11, end=27, type="CONTACT", text=t[11:27])])
        return out


def test_adjacent_names_merge_and_brackets_are_trimmed():
    c = TestClient(create_app(TokenModel()))
    r = c.post("/redact", json={"text": "Anna Berg (+49 7071 123456) wrote."})
    assert r.json()["text"] == "[NAME_1] ([CONTACT_1]) wrote."
    assert r.json()["placeholders"] == {"[NAME_1]": "Anna Berg", "[CONTACT_1]": "+49 7071 123456"}


def test_non_numeric_content_length_is_rejected_cleanly():
    c = TestClient(create_app(FakeModel()))
    r = c.post("/redact", content=b'{"text": "x"}',
               headers={"content-type": "application/json", "content-length": "abc"})
    assert r.status_code in (400, 413)
