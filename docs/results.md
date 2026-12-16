# Results

## TAB dev (127 ECHR judgments, up to 10 annotators each) — decisions are made here

Recall = share of gold mentions with ≥ 90 % of their characters redacted; metrics per annotator,
averaged; 95 % bootstrap intervals over documents in brackets. Leak rate = documents with at
least one direct identifier not redacted. Speed: documents per second (Mac for regex/Presidio;
one RTX 4090 for encoder and LLM; API: not comparable).

| System | Recall direct % | Recall quasi % | Precision % | Leak rate % | Docs/s |
|---|---|---|---|---|---|
| none | 0.0 (0–0) | 0.0 (0–0) | 100.0 (100–100) | 100.0 (100–100) | 7198 |
| regex | 0.5 (0–1) | 34.9 (31–39) | 93.4 (92–95) | 100.0 (100–100) | 879 |
| presidio | 21.4 (14–28) | 69.9 (65–75) | 47.6 (46–49) | 99.8 (99–100) | 13 |
| api | 87.7 (84–91) | 88.4 (86–90) | 44.9 (42–47) | 27.9 (19–38) | 0 |
| encoder | 98.7 (97–100) | 83.5 (81–85) | 88.2 (87–90) | 2.2 (0–5) | 42 |
| sft-1.7b | 96.6 (95–98) | 81.9 (80–84) | 86.2 (84–89) | 5.5 (2–9) | 5 |

- `none` redacts nothing; `api` = mistral-large-2512, zero-shot, same prompt and JSON format.
- `encoder` = XLM-RoBERTa-base token classifier, 3 epochs (4.5 min on one RTX 4090).
- `sft-1.7b` = Qwen3-1.7B + LoRA (r 16), 2 epochs (70 min).

### Findings so far
- **Regex alone leaks in every document**: it finds dates and formatted numbers (precision 93 %)
  but almost no names or case numbers. Presidio adds names but still leaks in 99.8 %.
- **A zero-shot large API model** catches far more but marks much that TAB does not (precision
  45 %), and still leaks in 28 % of documents: annotation conventions matter.
- **Fine-tuning on the target conventions is what makes the difference**; the small encoder is
  so far the best and fastest system.
- **Error analysis found an engineering bug, not a model weakness:** in joined cases listing
  dozens of application numbers, the LLM's answer hit the token limit, the cut JSON failed to
  parse and the whole chunk was lost. Salvaging complete items and allowing 2,048 output tokens
  raised the 1.7B model's direct recall from 92.6 % to 96.6 % and halved its leak rate (10.6 % →
  5.5 %).
