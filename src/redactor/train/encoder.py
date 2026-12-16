"""Fine-tune XLM-RoBERTa-base for token classification (BIO over the nine types). GPU server.

    python -m redactor.train.encoder --out runs/encoder
"""

import argparse

from redactor.schema import TYPES
from redactor.train.corpus import training_chunks
from redactor.train.data import bio_from_spans

LABELS = ["O"] + [f"{p}-{t}" for t in TYPES for p in ("B", "I")]
MAX_WORDS = 200  # ~ 300 subword tokens, below the 512 limit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--out", default="runs/encoder")
    ap.add_argument("--epochs", type=float, default=3)
    a = ap.parse_args()

    from datasets import Dataset
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    tok = AutoTokenizer.from_pretrained(a.model)
    label_id = {lab: i for i, lab in enumerate(LABELS)}

    def encode(doc):
        enc = tok(doc.text, truncation=True, max_length=512, return_offsets_mapping=True)
        labs = bio_from_spans(enc.pop("offset_mapping"), doc.spans)
        enc["labels"] = [-100 if lab is None else label_id[lab] for lab in labs]
        return dict(enc)

    rows = [encode(c) for c in training_chunks(MAX_WORDS)]
    ds = Dataset.from_list(rows).train_test_split(test_size=0.02, seed=0)
    model = AutoModelForTokenClassification.from_pretrained(
        a.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=label_id)
    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=16,
        per_device_eval_batch_size=32, learning_rate=3e-5, warmup_steps=0.05, weight_decay=0.01,
        bf16=True, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, logging_steps=100, report_to=[], seed=0)
    trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["test"],
                      data_collator=DataCollatorForTokenClassification(tok))
    trainer.train()
    trainer.save_model(f"{a.out}/final")
    tok.save_pretrained(f"{a.out}/final")


if __name__ == "__main__":
    main()
