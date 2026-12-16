"""Training data shared by the encoder and the LLM: chunked documents, BIO labels, SFT chats."""

import random

from redactor.chunks import chunk
from redactor.format import SYSTEM_PROMPT, target_json
from redactor.schema import Doc, Span


def chunk_doc(doc: Doc, max_words: int = 350, overlap: int = 50) -> list[Doc]:
    """Chunks of a document with the spans that lie fully inside each chunk."""
    out = []
    for n, (start, text) in enumerate(chunk(doc.text, max_words, overlap)):
        end = start + len(text)
        spans = [s.model_copy(update={"start": s.start - start, "end": s.end - start})
                 for s in doc.spans if s.start >= start and s.end <= end]
        out.append(doc.model_copy(update={"id": f"{doc.id}#{n}", "text": text, "spans": spans}))
    return out


def first_annotator(docs: list[Doc]) -> list[Doc]:
    """One annotation per document for training (TAB has several): the alphabetically first
    annotator, so labels within a document never contradict each other."""
    best: dict[str, Doc] = {}
    for d in docs:
        if d.id not in best or (d.annotator or "") < (best[d.id].annotator or ""):
            best[d.id] = d
    return list(best.values())


def bio_from_spans(offsets: list[tuple[int, int]], spans: list[Span]) -> list[str | None]:
    """Token labels; None for special tokens (offset (0, 0)), which the loss ignores."""
    labels: list[str | None] = []
    prev = None
    for a, b in offsets:
        if a == b:
            labels.append(None)
            prev = None
            continue
        hit = next((s for s in spans if s.start < b and a < s.end), None)
        if hit is None:
            labels.append("O")
            prev = None
        else:
            labels.append(("I-" if prev is hit else "B-") + hit.type)
            prev = hit
    return labels


def spans_from_bio(offsets: list[tuple[int, int]], labels: list[str | None],
                   text: str) -> list[Span]:
    """Spans from token labels; an I- tag without a preceding B- starts a new span."""
    spans, cur = [], None
    for (a, b), lab in zip(offsets, labels, strict=True):
        if lab is None or lab == "O" or a == b:
            cur = None
            continue
        tag, typ = lab.split("-", 1)
        if cur is not None and tag == "I" and cur[2] == typ:
            cur[1] = b
        else:
            cur = [a, b, typ]
            spans.append(cur)
    out = []
    for a, b, typ in spans:
        while a < b and text[a].isspace():
            a += 1
        out.append(Span(start=a, end=b, type=typ, text=text[a:b]))
    return out


def sft_examples(chunks: list[Doc], max_empty_share: float = 0.2, seed: int = 0) -> list[dict]:
    """Chat examples (system prompt, chunk, JSON target). Chunks without entities are capped at
    `max_empty_share` of the result so the model does not learn to answer 'nothing'."""
    full = [c for c in chunks if c.spans]
    empty = [c for c in chunks if not c.spans]
    keep = int(max_empty_share * len(full) / (1 - max_empty_share))
    rng = random.Random(seed)
    empty = rng.sample(empty, min(keep, len(empty)))
    docs = full + empty
    rng.shuffle(docs)
    return [{"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": c.text},
                          {"role": "assistant", "content": target_json(c)}]} for c in docs]


def dpo_pairs(chunks: list[Doc], outputs: list[str]) -> list[dict]:
    """Preference pairs where the model's own answer missed a gold mention: chosen = the gold
    list, rejected = the model's answer (TRL conversational format)."""
    from redactor.evaluate import _covered
    from redactor.format import locate

    pairs = []
    for doc, raw in zip(chunks, outputs, strict=True):
        spans, _ = locate(raw, doc.text)
        chars = {i for s in spans for i in range(s.start, s.end)}
        if any(not _covered(s.start, s.end, chars) for s in doc.spans):
            pairs.append({
                "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user", "content": doc.text}],
                "chosen": [{"role": "assistant", "content": target_json(doc)}],
                "rejected": [{"role": "assistant", "content": raw}]})
    return pairs
