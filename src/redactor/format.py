"""The model's task, its JSON output, and turning that output back into spans."""

import json
import re

from redactor.chunks import chunk
from redactor.schema import TYPES, Doc, Span

SYSTEM_PROMPT = (
    "You find personal data in a text so that it can be redacted before the text leaves the "
    "organisation. Mark every mention that identifies a person directly (names, contact "
    "details, ID numbers) and every detail that could identify them in combination (places, "
    "organisations, dates, demographic details, distinctive numbers or other facts).\n"
    f"Types: {', '.join(TYPES)}.\n"
    "Copy each mention exactly as it appears in the text. List each distinct mention once.\n"
    'Return only JSON: {"entities": [{"text": string, "type": string}]}'
)


def target_json(doc: Doc) -> str:
    """Training target: distinct (text, type) pairs in order of first appearance."""
    seen, entities = set(), []
    for s in sorted(doc.spans, key=lambda s: s.start):
        key = (s.text, s.type)
        if key not in seen:
            seen.add(key)
            entities.append({"text": s.text, "type": s.type})
    return json.dumps({"entities": entities}, ensure_ascii=False)


ENTITY = re.compile(r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"type"\s*:\s*"([A-Z]+)"\s*\}')


def _parse(raw: str):
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    # Output cut off (token limit): keep every complete {"text", "type"} item before the cut.
    items = [{"text": json.loads(f'"{t}"'), "type": typ} for t, typ in ENTITY.findall(raw or "")]
    return {"entities": items} if items else None


def _occurrences(needle: str, text: str) -> list[int]:
    out, i = [], text.find(needle)
    while i != -1:
        before = text[i - 1] if i > 0 else " "
        after = text[i + len(needle)] if i + len(needle) < len(text) else " "
        if not (needle[0].isalnum() and before.isalnum()) and \
                not (needle[-1].isalnum() and after.isalnum()):
            out.append(i)
        i = text.find(needle, i + 1)
    return out


def locate(raw: str, text: str) -> tuple[list[Span], int]:
    """Spans for every exact, word-bounded occurrence of each listed string. Strings that are
    not in the text, unknown types and malformed items are dropped and counted."""
    data = _parse(raw)
    items = data.get("entities") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return [], 0
    spans, dropped = [], 0
    for item in items:
        ok = isinstance(item, dict) and isinstance(item.get("text"), str) and \
            item["text"].strip() and item.get("type") in TYPES
        hits = _occurrences(item["text"], text) if ok else []
        if not hits:
            dropped += 1
        for i in hits:
            spans.append(Span(start=i, end=i + len(item["text"]), type=item["type"],
                              text=item["text"]))
    return spans, dropped


def predict_chunked(predictor, doc: Doc, max_words: int = 350, overlap: int = 50) -> list[Span]:
    """Run a predictor chunk by chunk and map the spans back to document offsets."""
    from redactor.redact import merge

    pieces = chunk(doc.text, max_words, overlap)
    docs = [Doc(id=f"{doc.id}#{n}", text=t, lang=doc.lang, source=doc.source)
            for n, (_, t) in enumerate(pieces)]
    spans = []
    for (start, _), found in zip(pieces, predictor.predict(docs), strict=True):
        spans += [s.model_copy(update={"start": s.start + start, "end": s.end + start})
                  for s in found]
    return merge(spans)


def predict_many(predictor, docs: list[Doc], overlap: int = 50) -> dict[str, list[Span]]:
    """All chunks of all documents in one predict call (vLLM batches them); chunk size from the
    predictor's `max_words` (default 350). Returns spans per document id, merged."""
    from redactor.redact import merge

    max_words = getattr(predictor, "max_words", 350)
    owners, pieces = [], []
    for d in docs:
        for start, text in chunk(d.text, max_words, overlap):
            owners.append((d.id, start))
            pieces.append(Doc(id=f"{d.id}#{start}", text=text, lang=d.lang, source=d.source))
    found = predictor.predict(pieces) if pieces else []
    spans: dict[str, list[Span]] = {d.id: [] for d in docs}
    for (doc_id, start), got in zip(owners, found, strict=True):
        spans[doc_id] += [s.model_copy(update={"start": s.start + start, "end": s.end + start})
                          for s in got]
    return {k: merge(v) for k, v in spans.items()}
