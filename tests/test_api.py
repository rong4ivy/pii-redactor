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
