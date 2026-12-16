"""Text Anonymization Benchmark (TAB, MIT licence): ECHR judgments with human annotations."""

import json
from pathlib import Path

from redactor.schema import TAB_TYPE, Doc, Span


def load_tab(path: Path) -> list[Doc]:
    """One Doc per (document, annotator). Spans are the mentions the annotator marked DIRECT or
    QUASI, i.e. those that must be masked; NO_MASK mentions are left out."""
    docs: list[Doc] = []
    for raw in json.loads(Path(path).read_text(encoding="utf-8")):
        text = raw["text"]
        for annotator, ann in raw["annotations"].items():
            spans = [Span(start=m["start_offset"], end=m["end_offset"],
                          type=TAB_TYPE.get(m["entity_type"], "OTHER"),
                          text=text[m["start_offset"]:m["end_offset"]],
                          identifier=m["identifier_type"])
                     for m in ann["entity_mentions"] if m["identifier_type"] in ("DIRECT", "QUASI")]
            docs.append(Doc(id=raw["doc_id"], text=text, lang="en", source="tab", spans=spans,
                            annotator=annotator))
    return docs
