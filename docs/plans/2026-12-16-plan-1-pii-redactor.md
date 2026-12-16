# PII Redactor — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** An on-premise service that replaces personal data in English and German text with
typed placeholders, built on a LoRA-fine-tuned small LLM and measured against Presidio, a
fine-tuned encoder and an API model on real court judgments (TAB).

**Architecture:** A Python package `redactor` with one internal document format (`Doc` with
character-offset `Span`s). Loaders convert TAB and ai4privacy into it; every system (Presidio,
encoder, API, fine-tuned LLM) is a `Predictor` returning spans; one evaluation module scores all
of them. Long texts are cut into overlapping chunks. The LLM returns a JSON list of
`{text, type}`; code locates those strings in the input and redacts — the model never rewrites
text. Training runs on the university server over SSH; everything else runs on the Mac.

**Tech Stack:** Python 3.12, pydantic, pytest, ruff; presidio-analyzer + spaCy models;
transformers, peft, trl, datasets, accelerate (server); vLLM (server, inference); FastAPI,
Docker; Mistral API (reference only); Faker (German set).

**Spec:** `docs/specs/2026-12-16-pii-redactor-design.md`

## Global Constraints

- Commits by Rong Wang, no Claude attribution lines.
- Placeholder types (fixed): `NAME, LOCATION, ORG, DATE, ID, CONTACT, DEMOGRAPHIC, NUMBER, OTHER`; placeholder text `[TYPE_n]`, `n` counting distinct values per type within one document.
- Gold standard on TAB: mentions with `identifier_type` DIRECT or QUASI must be masked; NO_MASK must not. Metrics are computed per annotator and averaged (TAB has up to 2 annotators per document).
- Decisions (model size, data mix, DPO) on TAB **dev** only; TAB **test** is run once per final system.
- The API baseline only ever sees public test data (TAB, ai4privacy, own synthetic set) and prints a cost estimate and requires `--yes` before running.
- Server: 2× RTX 4090 24 GB, jobs over plain SSH; host in the git-ignored `.env` as `REDACTOR_SSH=user@host`; always pin `CUDA_VISIBLE_DEVICES` and check that the GPU is free (`nvidia-smi`) before starting.
- Licences: ai4privacy open-pii-masking-500k CC BY 4.0 (attribute in README), TAB MIT. Raw data is not committed.
- Hermetic tests: no network, no GPU, no API in `pytest`.

## Review Focus

1. The same personal datum occurring several times in a document → every occurrence masked, all with the same placeholder.
2. A model returns a span that is not in the text (paraphrased, hallucinated, wrong case) → ignored and counted, never crashes, never masks something else.
3. Overlapping or nested spans (a name inside an address) → merged; the longer span wins; no text is lost or duplicated.
4. A document longer than the model context (TAB up to ~2,300 words) → chunked with overlap; a mention crossing a chunk boundary is still masked.
5. Unicode and odd characters (umlauts, ß, typographic quotes, brackets that look like placeholders) → character offsets stay correct and the output is valid.

---

### Task 1: Package, schema, loaders

**Files:** `pyproject.toml`, `.gitignore` (`.env`, `data/raw/`, `runs/`), `src/redactor/schema.py`, `src/redactor/data/tab.py`, `src/redactor/data/ai4privacy.py`, `scripts/download_data.sh`, `tests/test_data.py`, `tests/fixtures/` (3 trimmed TAB docs, 5 ai4privacy rows).

**Interfaces — Produces:**
- `Span(start: int, end: int, type: str, text: str, identifier: Literal["DIRECT","QUASI"] | None = None)`; `Doc(id: str, text: str, lang: str, source: str, spans: list[Span], annotator: str | None = None)` (pydantic).
- `TYPES` (the nine types); `TAB_TYPE = {"PERSON": "NAME", "CODE": "ID", "LOC": "LOCATION", "ORG": "ORG", "DATETIME": "DATE", "DEM": "DEMOGRAPHIC", "QUANTITY": "NUMBER", "MISC": "OTHER"}`; `AI4P_TYPE` mapping ai4privacy labels (GIVENNAME/SURNAME/TITLE→NAME; STREET/BUILDINGNUM/CITY/ZIPCODE→LOCATION; EMAIL/TELEPHONENUM→CONTACT; IDCARDNUM/DRIVERLICENSENUM/SOCIALNUM/TAXNUM/PASSPORTNUM and any other *NUM/card/account label→ID; DATE/TIME→DATE; AGE/SEX→DEMOGRAPHIC; unknown → OTHER).
- `load_tab(path: Path) -> list[Doc]` — one `Doc` per (document, annotator); spans = DIRECT and QUASI mentions only; `lang="en"`.
- `load_ai4privacy(path: Path, langs: set[str], limit: int | None, seed: int = 0) -> list[Doc]`.

- [ ] Tests first: TAB fixture yields one Doc per annotator; NO_MASK mentions absent; every span's `text == doc.text[start:end]`; ai4privacy rows filtered by language; label mapping incl. an unknown label → OTHER; umlaut offsets correct (Review Focus 5).
- [ ] Implement; `scripts/download_data.sh` fetches the three TAB JSON files and the ai4privacy parquet files for `en` and `de` into `data/raw/`.
- [ ] Run `pytest -q` and `bash scripts/download_data.sh`; record document counts per split in the commit message.
- [ ] Commit `feat: schema and loaders for TAB and ai4privacy`.

### Task 2: Chunking, model output format, redaction

**Files:** `src/redactor/chunks.py`, `src/redactor/format.py`, `src/redactor/redact.py`, `tests/test_format.py`, `tests/test_redact.py`.

**Interfaces — Produces:**
- `chunk(text: str, max_words: int = 350, overlap: int = 50) -> list[tuple[int, str]]` (start offset, chunk text; cut at sentence ends where possible).
- `SYSTEM_PROMPT` (exact task instruction, the nine types, JSON shape `{"entities": [{"text": str, "type": str}]}`); `target_json(doc: Doc) -> str` (distinct `{text,type}` in order of first appearance).
- `locate(raw: str, text: str) -> tuple[list[Span], int]` — parses model output, finds **every exact occurrence** of each string, drops unknown types and strings not found; returns (spans, number dropped).
- `merge(spans: list[Span]) -> list[Span]` (overlaps merged, longer wins); `redact(text: str, spans: list[Span]) -> tuple[str, dict[str, str]]` (redacted text, placeholder → original).
- `Predictor` protocol: `predict(docs: list[Doc]) -> list[list[Span]]`; `predict_chunked(predictor, doc)` maps chunk spans back to document offsets and merges.

- [ ] Tests first: repeated value → all occurrences, same placeholder (RF 1); invented / paraphrased string dropped and counted, malformed JSON → no spans, no exception (RF 2); nested name-in-address merged (RF 3); a mention crossing a chunk boundary recovered via overlap (RF 4); text containing `[NAME_1]` literally stays intact; offsets with umlauts and typographic quotes (RF 5).
- [ ] Implement; run `pytest -q` → pass. Commit `feat: chunking, JSON output format and redaction`.

### Task 3: Evaluation

**Files:** `src/redactor/evaluate.py`, `src/redactor/cli.py` (`redactor eval --system NAME --split dev|test`), `tests/test_evaluate.py`.

**Interfaces — Produces:** `score(gold: list[Doc], pred: dict[str, list[Span]]) -> dict` with:
- `recall_direct`, `recall_quasi`: share of gold mentions whose characters are ≥ 90 % covered by predicted spans; per annotator, then averaged;
- `precision`: share of predicted characters inside some gold DIRECT/QUASI mention (per annotator, averaged);
- `leak_rate`: share of documents with at least one DIRECT mention not covered;
- `by_type` recall; bootstrap 95 % intervals over documents (2,000 resamples, seed 0);
- `dropped_spans`, `docs_per_second`.

- [ ] Tests first with hand-computed small cases (full cover, partial 80 % = missed, two annotators averaged, leak counted once per document, deterministic bootstrap).
- [ ] Implement; results written to `runs/results/<date>-<system>-<split>.json`. Commit `feat: evaluation with leak rate and intervals`.

### Task 4: Baselines on the Mac — regex, Presidio and API reference

**Files:** `src/redactor/baselines/regex.py`, `src/redactor/baselines/presidio.py`, `src/redactor/baselines/api.py`, `tests/test_baselines.py`.

- Regex (added at Rong's request, 16 Dec): patterns only, no NER — e-mail→CONTACT, phone numbers (international and German formats)→CONTACT, IBAN (with checksum)→ID, credit-card numbers (Luhn)→ID, URLs and IP addresses→CONTACT, dates (numeric and written-out month names, EN/DE)→DATE, German postcodes followed by a capitalised word→LOCATION. Answers the question: how much does pattern matching alone cover, and what is left for a model?

- Presidio: analyzer with `en_core_web_lg` (en) and `de_core_news_lg` (de); its entity names mapped to the nine types; score threshold 0.35.
- API reference: Mistral `mistral-large-2512`, `SYSTEM_PROMPT`, chunked; `--yes` required after a printed estimate.
- [ ] Tests with a fake analyzer / fake API client (mapping, chunk reassembly, refusal without `--yes`); regex: each pattern with positive and negative examples (an IBAN with a wrong checksum is not matched; a 5-digit amount is not a postcode).
- [ ] Run all three on TAB dev; write the numbers into `docs/results.md` (dev only). Commit `feat: Presidio and API reference baselines`.

### Task 5: German check set

**Files:** `src/redactor/data/german.py`, `data/german_check.jsonl` (committed: synthetic), `tests/test_german.py`.
- 100 texts from 10 templates (e-mail to a landlord, insurance claim, doctor's letter, job application, invoice dispute, …) filled with Faker `de_DE`; spans recorded while filling (never re-detected). Seed fixed.
- [ ] Tests: every span text equals its slice; each template used; no template-placeholder residue.
- [ ] Generate; Rong spot-checks 10 texts for naturalness. Commit `data: German check set (synthetic)`.

### Task 6: Server setup — STOP for Rong: `REDACTOR_SSH` in `.env`

**Files:** `scripts/remote.sh` (`sync` = rsync code without data/raw and runs, `run GPU CMD` = check GPU free → `CUDA_VISIBLE_DEVICES=GPU nohup … &> runs/logs/…`, `fetch` = copy `runs/` back), `scripts/server_setup.sh` (venv, `pip install -e .[train]`, `nvidia-smi`, Hugging Face reachability).
- [ ] Rong adds `REDACTOR_SSH=user@host` to `.env` and confirms the key works.
- [ ] `scripts/remote.sh sync && ssh … bash scripts/server_setup.sh`; record Python/CUDA/torch versions and HF access in `docs/server.md`.

### Task 7: Encoder baseline (server)

**Files:** `src/redactor/train/encoder.py`, `src/redactor/baselines/encoder.py`, `tests/test_encoder_labels.py`.
- XLM-RoBERTa-base token classification, BIO over the nine types; training data = TAB train + 20k ai4privacy (en+de); 3 epochs; chunks of 350 words.
- [ ] Test (CPU, tiny): span ↔ BIO round trip incl. subword tokens.
- [ ] Train on GPU 0; predict and score TAB dev; add to `docs/results.md`. Commit `feat: XLM-R encoder baseline`.

### Task 8: LLM SFT (server)

**Files:** `src/redactor/train/sft.py`, `configs/sft-*.yaml`, `src/redactor/llm.py` (vLLM predictor), `tests/test_sft_data.py`.
- Training examples = chunks → (`SYSTEM_PROMPT`, chunk, `target_json`); data mix TAB train + 20k ai4privacy (en+de); chunks with no entities kept at ≤ 20 %.
- LoRA r=16, α=32, dropout 0.05, all linear layers, bf16, lr 2e-4, 2 epochs, max length 2,048 tokens; base models compared: a ~1.7B and a ~4B instruction model of one family (Qwen3).
- Decision rule (dev, fixed now): take the larger model only if it lowers the dev leak rate or raises DIRECT recall by ≥ 2 points.
- [ ] Test (CPU): example building, entity-free cap, prompt matches `SYSTEM_PROMPT`.
- [ ] Train both sizes (one per GPU), score on TAB dev with vLLM; record and decide. Commit `feat: LoRA SFT and model-size decision`.

### Task 9: Optional DPO (server)

- Run only if, on dev, the chosen SFT model's DIRECT recall is below the encoder's or its leak rate exceeds 5 %.
- Pairs from TAB train chunks: *chosen* = gold target, *rejected* = the SFT model's own output when it missed a gold DIRECT/QUASI mention. TRL `DPOTrainer`, β = 0.1, 1 epoch; adopt if dev leak rate drops ≥ 2 points without precision dropping > 5 points.
- [ ] Record the decision (run or skip, and why) in `docs/results.md`.

### Task 10: Test run and operating figures

- [ ] Each final system once on TAB test and on the German check set; throughput and p50/p95 latency per document on one RTX 4090; cost per 1,000 documents at a stated GPU-hour price; API cost from token counts.
- [ ] `docs/results.md`: one table (recall DIRECT/QUASI, precision, leak rate with intervals; speed; cost) and the decision story: when the fine-tuned LLM is worth it over the encoder.

### Task 11: Service and Docker

**Files:** `src/redactor/api.py` (FastAPI `POST /redact` → `{text, entities, placeholders}`; body ≤ 100 kB; backend URL of a vLLM server from env), `Dockerfile`, `tests/test_api.py` (fake backend).
- [ ] Tests: placeholder consistency, 413 on large bodies, backend down → 503 with message, never returns the original text on error.
- [ ] Implement; run the container on the server against vLLM; one live request. Commit `feat: redaction service`.

### Task 12: README and publication — STOP for Rong's OK before anything is public

- [ ] README: problem, results table, decision story, how to run, licences and attribution (ai4privacy CC BY 4.0, TAB MIT), limits (synthetic training data, English court texts).
- [ ] Ask Rong: push to GitHub (`rong4ivy/pii-redactor`)? Publish LoRA weights on Hugging Face?
