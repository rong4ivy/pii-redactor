# Results

**Question:** when is a fine-tuned small LLM worth it for redacting personal data, compared with
rules, Presidio, a fine-tuned encoder and a large API model?

**Answer (16 Dec 2026):**
- **In the domain it was trained on** (court judgments, TAB), the fine-tuned **XLM-RoBERTa
  encoder** is the best choice: it leaks in 2.0 % of unseen documents, as accurate as the
  fine-tuned Qwen3-4B (3.7 %) and **14× faster**. The LLM's one advantage, context-dependent
  (quasi) identifiers, only appears with a preference-tuned variant (RPO: 86.8 % vs 81.8 %), at a
  large cost in precision.
- **Outside that domain** (German everyday letters and e-mails), the large API model generalises
  best (leak 1 %), while both fine-tuned models leak in 22–29 % of texts: their German training
  data was synthetic and narrow.
- Rules and Presidio leak in almost every court judgment.

**Takeaway:** fine-tuning on the target domain's conventions is what makes redaction reliable,
and the cheapest model that can be fine-tuned well wins *in that domain*; for new domains the
training data must cover them, or a large model must be used where data may leave the
organisation.

## Metrics

Recall = share of gold mentions with ≥ 90 % of their characters redacted; metrics per annotator,
averaged (TAB has up to 10 annotators per judgment); 95 % bootstrap intervals over documents in
brackets. **Leak rate** = documents with at least one direct identifier not redacted. Speed =
documents per second on one RTX 4090 (regex/Presidio: MacBook CPU; API: not comparable).

## TAB test (127 unseen judgments) — each system run once

| System | Recall direct % | Recall quasi % | Precision % | Leak rate % | Docs/s |
|---|---|---|---|---|---|
| regex | 0.3 (0–1) | 35.1 (32–39) | 93.3 (92–95) | 99.8 (99–100) | 587 |
| presidio | 17.4 (11–24) | 72.8 (69–77) | 47.4 (45–49) | 99.5 (99–100) | 9 |
| api | 87.8 (83–92) | 86.2 (84–88) | 46.1 (44–48) | 25.3 (18–34) | – |
| **encoder** | **99.3** (99–100) | 81.8 (79–84) | **88.3** (87–90) | **2.0** (0–4) | **42** |
| sft-4b | 98.2 (96–100) | 81.7 (80–84) | 88.0 (86–90) | 3.7 (1–7) | 3 |
| rpo-4b | 97.8 (96–99) | **86.8** (85–89) | 61.8 (59–65) | 6.0 (2–10) | 2 |

## German check set (100 synthetic letters and e-mails; every span counted as direct)

| System | Recall direct % | Precision % | Leak rate % | Docs/s |
|---|---|---|---|---|
| regex | 40.0 (38–42) | 100.0 | 100.0 | 14,361 |
| presidio | 61.7 (58–66) | 92.6 (90–95) | 80.0 (72–88) | 87 |
| **api** | **99.6** (99–100) | 95.6 (94–97) | **1.0** (0–3) | – |
| encoder | 95.8 (94–97) | 98.1 (97–99) | 22.0 (14–30) | 278 |
| sft-4b | 93.4 (91–95) | 98.7 (98–99) | 29.0 (20–38) | 29 |

## TAB dev — where all decisions were made

| System | Recall direct % | Recall quasi % | Precision % | Leak rate % | Docs/s |
|---|---|---|---|---|---|
| none | 0.0 | 0.0 | – | 100.0 | – |
| regex | 0.5 (0–1) | 34.9 (31–39) | 93.4 (92–95) | 100.0 | 879 |
| presidio | 21.4 (14–28) | 69.9 (65–75) | 47.6 (46–49) | 99.8 (99–100) | 8 |
| api | 87.7 (84–91) | 88.4 (86–90) | 44.9 (42–47) | 27.9 (19–38) | – |
| encoder | 98.7 (97–100) | 83.5 (81–85) | 88.2 (87–90) | 2.2 (0–5) | 42 |
| sft-1.7b | 96.6 (95–98) | 81.9 (80–84) | 86.2 (84–89) | 5.5 (2–9) | 5 |
| sft-4b | 98.1 (97–99) | 84.1 (82–86) | 86.4 (84–89) | 3.1 (1–6) | 3 |
| dpo-4b | 94.3 (92–97) | 80.2 (76–83) | 46.1 (44–49) | 11.2 (7–17) | 1 |
| rpo-4b | 98.6 (98–100) | 87.6 (86–89) | 63.7 (61–67) | 2.4 (1–5) | 2 |

## Systems

- `regex`: patterns with checksums (e-mail, phone, IBAN, card, URL/IP, dates, postcode + city).
- `presidio`: Microsoft Presidio with spaCy `en_core_web_lg` / `de_core_news_lg`, threshold 0.35.
- `api`: mistral-large-2512, zero-shot, same prompt and JSON format as the LLM. Cost from token
  counts at a conservative €2 / €6 per million input / output tokens: €1.61 for the TAB test set.
- `encoder`: XLM-RoBERTa-base token classifier, 3 epochs, 4.5 min on one RTX 4090.
- `sft-1.7b`, `sft-4b`: Qwen3 + LoRA (r 16, all linear layers), 2 epochs (70 min / 2.5 h).
- `dpo-4b`, `rpo-4b`: preference tuning on top of `sft-4b` with 2,864 pairs where the SFT model
  missed gold mentions (chosen = gold list, rejected = its own answer).
- Training data of all fine-tuned systems: TAB train (one annotator per document) + 20,000
  ai4privacy rows (en/de).

## Cost per 1,000 documents (TAB-sized, ~700 words)

Assumption: €0.50 per RTX 4090 GPU hour.

| System | Docs/s | € per 1,000 documents |
|---|---|---|
| encoder | 42 | ≈ 0.003 |
| sft-4b (vLLM) | 3 | ≈ 0.05 |
| api (mistral-large) | – | ≈ 12.6, and the text leaves the organisation |

## Decisions (rules fixed before each run, all on dev)

1. **1.7B vs 4B:** the larger model only if it lowers the leak rate or raises direct recall by
   ≥ 2 points → 4B (leak 5.5 % → 3.1 %).
2. **DPO:** run only if the SFT model's direct recall is below the encoder's → yes (98.1 < 98.7).
   Adopt only if the leak rate drops ≥ 2 points without losing > 5 points of precision.
   - Plain DPO **failed**: direct recall 98.1 → 94.3, precision 86 → 46, leak 3.1 → 11.2 %,
     1,026 invented strings and 48 answers cut at the length limit. In every pair the chosen
     answer was the *longer* list, and the model learned "longer is better". Not adopted.
   - One pre-registered fix, **RPO** (DPO + SFT loss on the chosen answer): no drift, the best
     quasi recall (87.6 % on dev, 86.8 % on test), but precision 64 %. Not adopted by the rule;
     documented as a high-recall option where over-redaction is acceptable.

## Findings from error analysis

- **A truncation bug, not a model weakness.** Joined cases list dozens of application numbers;
  the LLM's answer hit the 1,024-token limit, the cut JSON failed to parse and every entity of
  that chunk was lost (1,230 missed ID mentions in 14 dev documents). Salvaging complete items
  and allowing 2,048 tokens raised the 1.7B model's direct recall from 92.6 % to 96.6 % and
  halved its leak rate.
- **Generative copying errors.** On the German set the LLM rewrote e-mail addresses
  (`…@hotmail.de` → `…@hotmail.com`, a dropped letter). Only exact strings are redacted, so 14
  addresses stayed in clear text. An encoder cannot make this error: it only marks existing
  text. Next step (not applied after seeing the test results): map the model's strings to the
  most similar passage of the input.
- **German organisations.** The encoder's German misses are almost all company and school
  names (21 of 22). The German set counts every span as direct; under TAB's conventions an
  employer is a quasi identifier, so the German leak rates overstate the risk for both models.
- **Domain shift.** The API model wins on German everyday text: the fine-tuned models saw only
  court judgments and synthetic data. Covering a new domain needs training data from it.

## Limits

- German training data is synthetic (ai4privacy); the German check set is synthetic too.
- TAB is English court language; results may not transfer to e-mails or medical records.
- Gold labels are TAB's (several annotators, varying conventions); precision partly reflects
  disagreement with the annotation style, not wrong redactions.
- Throughput is batched (all chunks of a split at once); per-request latency was not measured.
- API cost uses a conservative price estimate, not an invoice.
