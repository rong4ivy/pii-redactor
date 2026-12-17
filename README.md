# PII Redactor

Redact personal data **inside the organisation**, before text is sent to a cloud LLM. The service
replaces names, contact details, ID numbers and context-dependent identifiers with consistent
placeholders (`[NAME_1]`, `[ID_1]`, …) in English and German.

The project asks one engineering question with data: **when is a fine-tuned small LLM worth it
for this job**, compared with regular expressions, Microsoft Presidio, a fine-tuned encoder and a
large API model?

## Results (TAB test: 127 unseen court judgments)

| System | Direct identifiers caught | Quasi identifiers caught | Precision | Documents with a leak | Docs/s (1× RTX 4090) |
|---|---|---|---|---|---|
| Regular expressions | 0.3 % | 35 % | 93 % | 99.8 % | 587 (CPU) |
| Presidio | 17 % | 73 % | 47 % | 99.5 % | 9 (CPU) |
| Mistral large, zero-shot (API) | 88 % | 86 % | 46 % | 25 % | – |
| **XLM-RoBERTa, fine-tuned** | **99.3 %** | 82 % | **88 %** | **2.0 %** | **42** |
| Qwen3-4B, LoRA SFT | 98.2 % | 82 % | 88 % | 3.7 % | 3 |
| Qwen3-4B, SFT + RPO | 97.8 % | **87 %** | 62 % | 6.0 % | 2 |

95 % intervals, the development results, the German check set and all decisions are in
[`docs/results.md`](docs/results.md). In short:

- **Fine-tuning on the target domain is what works.** Rules and Presidio leak in nearly every
  judgment; a large model without fine-tuning in a quarter of them.
- **The cheapest model that fine-tunes well wins in-domain:** the encoder matches the 4B LLM and
  is 14× faster (≈ €0.003 vs €0.05 per 1,000 documents).
- **Out of domain the picture flips:** on German everyday letters the API model leaks in 1 % of
  texts, the fine-tuned models in 22–29 % (their German data was synthetic).
- **Preference tuning needs care:** plain DPO learned "longer lists are better" and invented
  entries (precision 86 % → 46 %); RPO (DPO + SFT loss) fixed the drift and gave the best quasi
  recall, at a cost in precision.
- **Error analysis found engineering bugs, not model limits:** truncated JSON answers lost whole
  chunks (fixed: direct recall +4 points), and the LLM sometimes miscopies strings
  (`@hotmail.de` → `@hotmail.com`), which an encoder cannot do.

## Models

- Encoder (recommended): [rong4ivy/Llama-pii-redactor-xlmr-base](https://huggingface.co/rong4ivy/Llama-pii-redactor-xlmr-base)
- LLM adapter: [rong4ivy/Llama-pii-redactor-qwen3-4b-lora](https://huggingface.co/rong4ivy/Llama-pii-redactor-qwen3-4b-lora) (for Qwen/Qwen3-4B)

Both are named "Llama-…" as the Llama Community License requires for models trained on the
ai4privacy data; they are not Llama models.

## How it works

```
text ─► chunks (≤ 350 words, 50 overlap) ─► model ─► spans ─► merge ─► [TYPE_n] placeholders
                                        encoder: BIO tags per token
                                        LLM: JSON list {text, type}, located in the input
```

The LLM never rewrites the text: it lists strings, and code locates them in the input; strings
that do not occur are dropped. If the model fails, the service returns an error, never the
unredacted text.

## Run

```bash
pip install -e ".[dev,baselines,data]"
bash scripts/download_data.sh              # TAB (MIT) + ai4privacy en/de
redactor eval regex --split dev            # every system: regex, presidio, api, encoder, llm
pytest -q                                  # 81 tests, no network or GPU needed
```

Training on a GPU server (two RTX 4090 were used): `scripts/remote.sh` syncs code and data and
starts jobs only on a free GPU; `python -m redactor.train.encoder`, `python -m redactor.train.sft
--model Qwen/Qwen3-4B`, `python -m redactor.train.dpo …`.

Service (encoder backend, runs on CPU):

```bash
docker build -t pii-redactor .
docker run -p 8000:8000 -v $PWD/models/encoder:/models/encoder pii-redactor
curl -s localhost:8000/redact -H 'content-type: application/json' \
     -d '{"text": "Anna Berg (anna@example.org) lives in Ulm."}'
```

## Data and licences

- **TAB** — Text Anonymization Benchmark (Pilán et al., 2022), ECHR judgments, MIT licence.
- **ai4privacy open-pii-masking-500k** — CC BY 4.0 and, because it was generated with Llama 3.1/3.3,
  the **Llama Community License**. Models trained on it and distributed must be named "Llama-…",
  display "Built with Llama" and include the Llama licence. Built with Llama.
- The German check set (`data/german_check.jsonl`) is synthetic (Faker), made for this project.

## Limits

German training and check data are synthetic; TAB is English court language; gold labels follow
TAB's annotation conventions. See [`docs/results.md`](docs/results.md).

Code: MIT. Author: Rong Wang.
