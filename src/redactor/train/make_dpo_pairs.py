"""Run the SFT model over TAB train chunks and keep the cases where it missed gold mentions.

    python -m redactor.train.make_dpo_pairs --model runs/sft-4b-merged --out runs/dpo_pairs.jsonl
"""

import argparse
import json
from pathlib import Path

from redactor.data.tab import load_tab
from redactor.format import SYSTEM_PROMPT
from redactor.train.data import chunk_doc, dpo_pairs, first_annotator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="runs/dpo_pairs.jsonl")
    a = ap.parse_args()

    from redactor.llm import LlmPredictor

    docs = first_annotator(load_tab(Path("data/raw/tab/echr_train.json")))
    chunks = [c for d in docs for c in chunk_doc(d, 350, 50) if c.spans]
    p = LlmPredictor(a.model, None)
    chats = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": c.text}]
             for c in chunks]
    outs = p.llm.chat(chats, p.params, chat_template_kwargs={"enable_thinking": False})
    pairs = dpo_pairs(chunks, [o.outputs[0].text for o in outs])
    with open(a.out, "w") as f:
        for x in pairs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs from {len(chunks)} chunks with gold mentions")


if __name__ == "__main__":
    main()
