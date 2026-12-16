"""HTTP service: POST /redact returns the text with personal data replaced by placeholders.

The default backend is the fine-tuned encoder (best in-domain results, runs on CPU); set
REDACTOR_BACKEND=llm with REDACTOR_BASE / REDACTOR_ADAPTER for the LLM (needs a GPU).
"""

import logging
import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from redactor.format import predict_many
from redactor.redact import redact, tidy
from redactor.schema import Doc

MAX_BYTES = 100_000
log = logging.getLogger("redactor.api")


class RedactRequest(BaseModel):
    text: str
    lang: str = "en"


def create_app(predictor) -> FastAPI:
    app = FastAPI(title="PII Redactor", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def size_limit(request: Request, call_next):
        size = request.headers.get("content-length")
        if request.method == "POST" and (size is None or not size.isdigit()
                                         or int(size) > MAX_BYTES + 1000):
            return JSONResponse({"detail": "request too large"}, status_code=413)
        return await call_next(request)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/redact")
    def redact_text(req: RedactRequest):
        if len(req.text.encode()) > MAX_BYTES:
            return JSONResponse({"detail": "text too large"}, status_code=413)
        try:
            spans = predict_many(predictor, [Doc(id="r", text=req.text, lang=req.lang,
                                                 source="api")])["r"]
        except Exception as e:  # never fall back to returning the unredacted text
            log.error("redaction backend failed: %s", type(e).__name__)
            return JSONResponse({"detail": "redaction backend unavailable"}, status_code=503)
        spans = tidy(req.text, spans)
        text, placeholders = redact(req.text, spans)
        return {"text": text, "placeholders": placeholders,
                "entities": [{"type": s.type, "start": s.start, "end": s.end} for s in spans]}

    return app


def app_from_env() -> FastAPI:
    if os.environ.get("REDACTOR_BACKEND", "encoder") == "llm":
        from redactor.llm import LlmPredictor

        predictor = LlmPredictor(os.environ["REDACTOR_BASE"], os.environ.get("REDACTOR_ADAPTER"))
    else:
        from redactor.baselines.encoder import EncoderPredictor

        predictor = EncoderPredictor(os.environ.get("REDACTOR_MODEL", "models/encoder"))
    return create_app(predictor)
