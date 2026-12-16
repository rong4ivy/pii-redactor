"""Reference: a large model behind an API, same prompt and output format as the fine-tuned
model. Only ever run on public test data — sending private text out is the problem itself."""

import os

from redactor.format import SYSTEM_PROMPT, locate
from redactor.schema import Doc, Span

MODEL = "mistral-large-2512"
EUR_PER_MTOK = {"in": 2.0, "out": 6.0}  # conservative estimate for the cost guard


class MistralClient:
    def __init__(self, model: str = MODEL):
        from mistralai.client import Mistral

        key = os.environ.get("MISTRAL_API_KEY")
        if not key:
            raise RuntimeError("MISTRAL_API_KEY not set (put it in .env)")
        self.model = model
        self.client = Mistral(api_key=key, server="eu", timeout_ms=60_000)

    def complete(self, system: str, user: str) -> tuple[str, dict]:
        r = self.client.chat.complete(
            model=self.model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        u = r.usage
        return r.choices[0].message.content, {"prompt_tokens": u.prompt_tokens,
                                              "completion_tokens": u.completion_tokens}


class ApiPredictor:
    def __init__(self, client=None):
        self.client = client or MistralClient()
        self.dropped = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def predict(self, docs: list[Doc]) -> list[list[Span]]:
        out = []
        for d in docs:
            raw, usage = self.client.complete(SYSTEM_PROMPT, d.text)
            for k in self.usage:
                self.usage[k] += usage.get(k, 0)
            spans, dropped = locate(raw, d.text)
            self.dropped += dropped
            out.append(spans)
        return out


def estimate_eur(texts: list[str]) -> float:
    """Upper estimate: ~4 characters per token, prompt overhead, output a third of the input."""
    tokens_in = sum(len(t) / 4 + len(SYSTEM_PROMPT) / 4 + 50 for t in texts)
    return (tokens_in * EUR_PER_MTOK["in"] + tokens_in / 3 * EUR_PER_MTOK["out"]) / 1e6


def cost_eur(usage: dict) -> float:
    return (usage["prompt_tokens"] * EUR_PER_MTOK["in"]
            + usage["completion_tokens"] * EUR_PER_MTOK["out"]) / 1e6

