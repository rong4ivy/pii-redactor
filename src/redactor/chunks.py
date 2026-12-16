"""Cut long texts into overlapping chunks that fit the model context."""

import re

SENTENCE_END = re.compile(r"[.!?;:]$")


def chunk(text: str, max_words: int = 350, overlap: int = 50) -> list[tuple[int, str]]:
    """(start offset, chunk text) windows of at most `max_words` words, overlapping by about
    `overlap` words so a mention cut at one boundary is whole in the next chunk. A window ends
    at a sentence end in its last 100 words where there is one."""
    words = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]
    if len(words) <= max_words:
        return [(0, text)]
    out, i = [], 0
    while True:
        j = min(i + max_words, len(words))
        if j < len(words):
            for k in range(j, max(i + overlap + 1, j - 100), -1):
                if SENTENCE_END.search(words[k - 1][2]):
                    j = k
                    break
        start = words[i][0]
        end = len(text) if j == len(words) else words[j - 1][1]
        out.append((start, text[start:end]))
        if j == len(words):
            return out
        i = max(j - overlap, i + 1)
