"""Baselines: regex-only, Presidio (fake analyzer), API reference (fake client)."""

import pytest

from redactor.baselines.regex import find
from redactor.schema import Doc


def found(text):
    return {(text[s.start:s.end], s.type) for s in find(text)}


@pytest.mark.parametrize("text,expected", [
    ("Mail anna.berg+x@uni-tuebingen.de now", ("anna.berg+x@uni-tuebingen.de", "CONTACT")),
    ("See https://example.org/a?b=1 for more", ("https://example.org/a?b=1", "CONTACT")),
    ("Server 192.168.0.12 is down", ("192.168.0.12", "CONTACT")),
    ("IBAN DE89 3704 0044 0532 0130 00 please", ("DE89 3704 0044 0532 0130 00", "ID")),
    ("Card 4111 1111 1111 1111 expired", ("4111 1111 1111 1111", "ID")),
    ("Tel. +49 7071 29-12345 anytime", ("+49 7071 29-12345", "CONTACT")),
    ("Ruf an: 0171 2345678", ("0171 2345678", "CONTACT")),
    ("Born on 14.12.1970 in", ("14.12.1970", "DATE")),
    ("on 3 March 2005 the", ("3 March 2005", "DATE")),
    ("am 3. März 2005 wurde", ("3. März 2005", "DATE")),
    ("On June 5, 2009, the", ("June 5, 2009", "DATE")),
    ("wohnt in 72076 Tübingen seit", ("72076 Tübingen", "LOCATION")),
])
def test_regex_positive(text, expected):
    assert expected in found(text)


@pytest.mark.parametrize("text", [
    "IBAN DE88 3704 0044 0532 0130 00 has a wrong checksum",
    "Card 4111 1111 1111 1112 fails Luhn",
    "It costs 12345 Euro in total",
    "The ratio was 1.5 and 3.25",
    "Version 2.0.1 released",
    "Section 300.10.20.400 of the code",
])
def test_regex_negative(text):
    assert found(text) == set()


def test_regex_predictor_works_per_document():
    from redactor.baselines.regex import RegexPredictor

    docs = [Doc(id="a", text="Mail a@b.de", lang="en", source="t"),
            Doc(id="b", text="nothing", lang="en", source="t")]
    out = RegexPredictor().predict(docs)
    assert [len(x) for x in out] == [1, 0]


class _R:
    def __init__(self, start, end, entity_type, score):
        self.start, self.end, self.entity_type, self.score = start, end, entity_type, score


class FakeAnalyzer:
    def __init__(self):
        self.calls = []

    def analyze(self, text, language):
        self.calls.append(language)
        return [_R(0, 9, "PERSON", 0.85), _R(19, 22, "LOCATION", 0.3),
                _R(26, 31, "ORGANIZATION", 0.9), _R(10, 18, "STRANGE_THING", 0.9)]


def test_presidio_maps_types_and_applies_threshold():
    from redactor.baselines.presidio import PresidioPredictor

    text = "Anna Berg lives in Ulm at Bosch."
    analyzer = FakeAnalyzer()
    (spans,) = PresidioPredictor(analyzer=analyzer).predict(
        [Doc(id="d", text=text, lang="de", source="t")])
    assert {(text[s.start:s.end], s.type) for s in spans} == {
        ("Anna Berg", "NAME"), ("Bosch", "ORG"), ("lives in", "OTHER")}  # Ulm below 0.35
    assert analyzer.calls == ["de"]


class FakeClient:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, system, user):
        self.calls += 1
        return self.reply, {"prompt_tokens": 100, "completion_tokens": 10}


def test_api_predictor_locates_and_counts_dropped():
    from redactor.baselines.api import ApiPredictor

    client = FakeClient('{"entities": [{"text": "Anna Berg", "type": "NAME"},'
                        ' {"text": "Hans", "type": "NAME"}]}')
    p = ApiPredictor(client=client)
    (spans,) = p.predict([Doc(id="d", text="Anna Berg lives in Ulm.", lang="en", source="t")])
    assert [s.text for s in spans] == ["Anna Berg"] and p.dropped == 1
    assert p.usage == {"prompt_tokens": 100, "completion_tokens": 10}


def test_api_run_needs_confirmation(monkeypatch):
    from pathlib import Path

    from typer.testing import CliRunner

    from redactor.cli import app

    fixture = Path(__file__).parent / "fixtures" / "tab_sample.json"
    res = CliRunner().invoke(app, ["eval", "api", "--data", str(fixture)])
    assert res.exit_code != 0 and "estimated cost" in res.output.lower()


def test_mistral_client_retries_rate_limits(monkeypatch):
    from types import SimpleNamespace

    from redactor.baselines import api

    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    calls = []

    class RateLimited(Exception):
        status_code = 429

    def complete(**kw):
        calls.append(1)
        if len(calls) < 3:
            raise RateLimited("rate_limited")
        msg = SimpleNamespace(content='{"entities": []}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1))

    client = api.MistralClient.__new__(api.MistralClient)
    client.model = "m"
    client.client = SimpleNamespace(chat=SimpleNamespace(complete=complete))
    assert client.complete("s", "u")[0] == '{"entities": []}' and len(calls) == 3


def test_mistral_client_does_not_retry_other_errors(monkeypatch):
    from types import SimpleNamespace

    from redactor.baselines import api

    monkeypatch.setattr(api.time, "sleep", lambda s: None)

    def complete(**kw):
        raise ValueError("bad request")

    client = api.MistralClient.__new__(api.MistralClient)
    client.model = "m"
    client.client = SimpleNamespace(chat=SimpleNamespace(complete=complete))
    with pytest.raises(ValueError):
        client.complete("s", "u")


def test_mistral_client_retries_timeouts(monkeypatch):
    from types import SimpleNamespace

    from redactor.baselines import api

    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    calls = []

    class ReadTimeout(Exception):
        pass

    def complete(**kw):
        calls.append(1)
        if len(calls) < 2:
            raise ReadTimeout("The read operation timed out")
        msg = SimpleNamespace(content='{"entities": []}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1))

    client = api.MistralClient.__new__(api.MistralClient)
    client.model = "m"
    client.client = SimpleNamespace(chat=SimpleNamespace(complete=complete))
    client.complete("s", "u")
    assert len(calls) == 2


def test_api_predictor_counts_failed_chunks_and_continues():
    from redactor.baselines.api import ApiPredictor

    class Broken:
        def complete(self, system, user):
            raise RuntimeError("down")

    p = ApiPredictor(client=Broken())
    out = p.predict([Doc(id="d", text="Anna Berg", lang="en", source="t")] * 2)
    assert out == [[], []] and p.errors == 2
