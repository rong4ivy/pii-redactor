"""Predictor for the fine-tuned XLM-RoBERTa token classifier."""

from redactor.redact import merge
from redactor.schema import Doc, Span
from redactor.train.data import spans_from_bio
from redactor.train.encoder import MAX_WORDS


class EncoderPredictor:
    max_words = MAX_WORDS

    def __init__(self, model_dir: str = "runs/encoder/final", device: str | None = None):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label

    def predict(self, docs: list[Doc]) -> list[list[Span]]:
        out = []
        for d in docs:
            enc = self.tok(d.text, truncation=True, max_length=512, return_offsets_mapping=True,
                           return_tensors="pt")
            offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
            with self.torch.no_grad():
                logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits[0]
            ids = logits.argmax(-1).tolist()
            labels = [None if a == b else self.id2label[i] for (a, b), i in zip(offsets, ids,
                                                                                strict=True)]
            out.append(merge(spans_from_bio(offsets, labels, d.text)))
        return out
