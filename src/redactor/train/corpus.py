"""The training mix (same for encoder and LLM): TAB train (one annotator per document) plus a
seeded sample of ai4privacy en/de, all cut into chunks."""

from pathlib import Path

from redactor.data.ai4privacy import load_ai4privacy
from redactor.data.tab import load_tab
from redactor.train.data import chunk_doc, first_annotator

N_AI4P = 20_000


def training_chunks(max_words: int, overlap: int = 50, n_ai4p: int = N_AI4P,
                    raw: Path = Path("data/raw")) -> list:
    tab = first_annotator(load_tab(raw / "tab" / "echr_train.json"))
    ai4p = load_ai4privacy(raw / "ai4privacy" / "train_en_de.jsonl", {"en", "de"}, n_ai4p)
    return [c for d in tab + ai4p for c in chunk_doc(d, max_words, overlap)]
