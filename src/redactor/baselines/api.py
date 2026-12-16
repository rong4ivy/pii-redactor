"""Reference: a large model behind an API, same prompt and output format as the fine-tuned
model. Only ever run on public test data — sending private text out is the problem itself."""

import os
import time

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
        self.client = Mistral(api_key=key, server="eu", timeout_ms=120_000)

    def complete(self, system: str, user: str, retries: int = 6) -> tuple[str, dict]:
        """One chat call; transient errors (rate limits, timeouts, 5xx) are retried with growing
        waits."""
        for attempt in range(retries + 1):
            try:
                r = self.client.chat.complete(
                    model=self.model, temperature=0, response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}])
                break
            except Exception as e:
                transient = getattr(e, "status_code", None) in (429, 500, 502, 503) or \
                    "rate_limit" in str(e) or "Timeout" in type(e).__name__
                if not transient or attempt == retries:
                    raise
                time.sleep(min(60, 2 ** attempt))
        u = r.usage
        return r.choices[0].message.content, {"prompt_tokens": u.prompt_tokens,
                                              "completion_tokens": u.completion_tokens}


class ApiPredictor:
    def __init__(self, client=None):
        self.client = client or MistralClient()
        self.dropped = 0
        self.errors = 0  # chunks that failed after all retries (counted as finding nothing)
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def predict(self, docs: list[Doc]) -> list[list[Span]]:
        out = []
        for d in docs:
            try:
                raw, usage = self.client.complete(SYSTEM_PROMPT, d.text)
            except Exception:
                self.errors += 1
                out.append([])
                continue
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

