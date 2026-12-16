"""Presidio baseline: Microsoft's open-source PII detector (patterns + spaCy NER)."""

from redactor.redact import merge
from redactor.schema import Doc, Span

PRESIDIO_TYPE = {
    "PERSON": "NAME", "LOCATION": "LOCATION", "ORGANIZATION": "ORG", "NRP": "DEMOGRAPHIC",
    "DATE_TIME": "DATE", "EMAIL_ADDRESS": "CONTACT", "PHONE_NUMBER": "CONTACT", "URL": "CONTACT",
    "IP_ADDRESS": "CONTACT", "IBAN_CODE": "ID", "CREDIT_CARD": "ID", "CRYPTO": "ID",
    "MEDICAL_LICENSE": "ID", "US_SSN": "ID", "US_PASSPORT": "ID", "US_DRIVER_LICENSE": "ID",
    "US_BANK_NUMBER": "ID", "US_ITIN": "ID", "UK_NHS": "ID",
}
THRESHOLD = 0.35


MODELS = {"en": "en_core_web_lg", "de": "de_core_news_lg"}


def _engine():
    """Presidio with the spaCy models that are installed (English is required)."""
    import spacy
    from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    langs = [lang for lang, m in MODELS.items() if spacy.util.is_package(m)]
    if "en" not in langs:
        raise RuntimeError("install en_core_web_lg: python -m spacy download en_core_web_lg")
    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": lang, "model_name": MODELS[lang]} for lang in langs],
    }).create_engine()
    # Presidio registers its recognizers for English only unless asked for more languages.
    registry = RecognizerRegistry(supported_languages=langs)
    registry.load_predefined_recognizers(languages=langs, nlp_engine=nlp)
    return AnalyzerEngine(nlp_engine=nlp, registry=registry, supported_languages=langs)


class PresidioPredictor:
    def __init__(self, analyzer=None, threshold: float = THRESHOLD):
        self.analyzer = analyzer or _engine()
        self.threshold = threshold

    def predict(self, docs: list[Doc]) -> list[list[Span]]:
        out = []
        for d in docs:
            lang = d.lang if d.lang in ("en", "de") else "en"
            spans = [Span(start=r.start, end=r.end, type=PRESIDIO_TYPE.get(r.entity_type, "OTHER"),
                          text=d.text[r.start:r.end])
                     for r in self.analyzer.analyze(text=d.text, language=lang)
                     if r.score >= self.threshold]
            out.append(merge(spans))
        return out
