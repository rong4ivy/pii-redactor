#!/usr/bin/env bash
# Download the training/evaluation data into data/raw/ (not committed).
#   TAB (MIT): the three ECHR splits.
#   ai4privacy open-pii-masking-500k (CC BY 4.0 + Llama Community License): only en/de rows kept.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/tab data/raw/ai4privacy
TAB=https://raw.githubusercontent.com/NorskRegnesentral/text-anonymization-benchmark/master
for split in train dev test; do
  [ -s "data/raw/tab/echr_$split.json" ] || curl -sfL -o "data/raw/tab/echr_$split.json" "$TAB/echr_$split.json"
done
AI4P=https://huggingface.co/datasets/ai4privacy/open-pii-masking-500k-ai4privacy/resolve/main/data
for part in train/train validation/test; do
  out="data/raw/ai4privacy/$(basename "$part")_en_de.jsonl"
  [ -s "$out" ] || curl -sfL "$AI4P/$part.jsonl" | python3 -c '
import json, sys
for line in sys.stdin:
    r = json.loads(line)
    if r.get("language") in ("en", "de"):
        print(json.dumps({k: r[k] for k in ("uid", "language", "source_text", "privacy_mask")}, ensure_ascii=False))
' > "$out"
done
wc -l data/raw/ai4privacy/*.jsonl
python3 -c "
import json
for s in ('train','dev','test'):
    d = json.load(open(f'data/raw/tab/echr_{s}.json')); print('TAB', s, len(d), 'documents')"
