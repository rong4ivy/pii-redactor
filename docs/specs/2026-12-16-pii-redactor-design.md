# PII Redactor — Design

**Status:** draft for Rong's review · 16 Dec 2026

## 1. Why

Companies want to use cloud LLMs on contracts, e-mails and tickets, but data protection (GDPR)
forbids sending personal data out. A redactor that runs **inside the company** replaces personal
data with placeholders before any text leaves. It must above all **not miss** personal data:
a missed name is a data leak; an over-redacted word is only a nuisance.

**Portfolio goal:** a hands-on **LLM fine-tuning** project (LoRA SFT, optionally DPO) with a
clear production argument (on-premise, cost, latency) and a rigorous before/after evaluation
against real data.

## 2. What it does

`POST /redact {text}` → the text with personal data replaced by typed placeholders
(`[NAME_1]`, `[ADDRESS_1]`, `[IBAN_1]` …), plus the list of replaced spans. The same person gets
the same placeholder throughout a document. English and German.

## 3. Approaches considered

| Approach | Pros | Cons | Role |
|---|---|---|---|
| Rules + standard NER (Microsoft Presidio) | free, fast, widely used | misses context-dependent identifiers | **baseline** |
| Fine-tuned encoder for token classification (e.g. XLM-RoBERTa-base) | the classic strong PII approach; very fast | fixed label set, weak on identifiers that only context reveals | **strong baseline** |
| Zero-shot large LLM via API (Mistral) | no training | data leaves the company — the very problem | **reference ceiling** (on public test data only) |
| **Fine-tuned small generative LLM (LoRA)** | context understanding on-premise; one model for many entity types | slower than an encoder | **main model** |

The honest question the project answers: *when is a fine-tuned small LLM worth it over a
fine-tuned encoder?* Hypothesis (to be measured, not assumed): the encoder is as good on
**direct identifiers** (names, numbers) and cheaper; the LLM is better on **quasi-identifiers**
(e.g. "the applicant's brother, a police officer in Ankara"), which TAB annotates separately.

## 4. Data (licences checked 16 Dec 2026)

| Data | Use | Licence |
|---|---|---|
| **ai4privacy open-pii-masking-500k** (~580k rows, 8 languages incl. en, de; typed spans) | training (sample of en + de) | CC BY 4.0 **plus Llama Community License** (generated with Llama 3.1/3.3): a published model trained on it must be named "Llama-…", show "Built with Llama" and ship the Llama licence; commercial use may need ai4privacy's written permission |
| **TAB** (1,268 real ECHR judgments, human annotations of direct and quasi identifiers) | training (train split) and **main test set** (test split) | MIT |
| Small hand-checked German set (e-mails/letters built from templates with fake data, ~100 texts) | German sanity test | own |

Training mixes synthetic (broad entity coverage) with real (TAB). Test results are reported
separately for the real (TAB test) and the synthetic sets.

## 5. Model and training

- **Output format:** the model returns JSON, a list of `{text, type}`; code locates each span in
  the input (exact match, else not used) and replaces it. The input text is never rewritten by
  the model, so it cannot be altered or hallucinated — same idea as the quote check in AI Act
  Kompass.
- **Base model:** a small instruction model, 1.7–4B (Qwen3 family or comparable), chosen on dev;
  an 8B model only as an optional QLoRA experiment.
- **SFT:** LoRA (bf16) with TRL on the training mix, on **2× RTX 4090 (24 GB each)**, jobs started
  directly over SSH (tmux/nohup, pinned with `CUDA_VISIBLE_DEVICES`).
- **Optional DPO** (only if SFT leaves a measurable recall gap): preference pairs where the
  *rejected* answer misses spans the *chosen* answer contains — directly targeting leaks.
- **Encoder baseline:** XLM-RoBERTa-base token classification on the same data.

## 6. Evaluation

- **Main metrics:** recall of personal data (per identifier type, DIRECT vs QUASI — TAB's own
  evaluation script), precision, and **leak rate** (documents with at least one missed direct
  identifier). Bootstrap intervals over documents.
- **Operational metrics:** throughput, p50/p95 latency, cost per 1,000 documents (GPU hour
  price), memory.
- **Discipline from AI Act Kompass:** decisions (model size, data mix, DPO yes/no) on dev only;
  TAB test run once per final configuration; decision rules written down before runs.

## 7. Deployment

vLLM serving the LoRA-merged model, FastAPI `/redact`, Docker; documented as an on-premise
component. Optional: a small demo page. Optional integration as a pre-processing step in AI Act
Kompass.

## 8. Plan (about 3 weeks)

1. Data pipeline and baselines (Presidio, API reference), evaluation harness on TAB dev — week 1.
2. Encoder baseline and LLM SFT; model-size and data-mix decisions on dev — week 2.
3. Optional DPO; one test run; serving, Docker, report, README — week 3.

## 9. Open points for Rong

- **Server:** confirmed 2× RTX 4090, 24 GB each, idle; jobs run directly over SSH (16 Dec). Still
  open: Hugging Face access from the server, Python version, free disk space; whether the
  2× A100 machine mentioned earlier is also available.
- **Publishing:** model weights on Hugging Face (allowed by both licences) — yes or no?
- Project and repository name (working title: `pii-redactor`).
