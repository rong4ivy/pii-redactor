"""German check set: everyday letters and e-mails filled with fake data (Faker de_DE).

Spans are recorded while each slot is filled, so the labels are exact by construction (never
re-detected). The texts are synthetic; the set checks German handling, it is not a benchmark
of real documents.
"""

import json
import random
import re
from pathlib import Path

from redactor.schema import Doc, Span

TEMPLATES = [
    # 0 landlord e-mail
    "Sehr geehrte Frau {last_name},\n\nin meiner Wohnung ({street}, {city_line}) tropft seit "
    "dem {date} die Heizung. Bitte rufen Sie mich unter {phone} zurück.\n\nMit freundlichen "
    "Grüßen\n{name}",
    # 1 insurance claim
    "Schadenmeldung zur Versicherungsnummer {policy}\n\nAm {date} wurde mein Fahrrad vor dem Haus "
    "{street}, {city_line} gestohlen. Bitte überweisen Sie die Entschädigung auf das Konto "
    "{iban}.\n\n{name}",
    # 2 doctor's letter
    "Arztbrief\n\nName: {name}, geb. {birth}\nKrankenversichertennummer: {kvnr}\n\nWir "
    "berichten über die stationäre Behandlung vom {date}. Wohnort: {city_line}.",
    # 3 job application
    "Bewerbung um die Stelle in der Sachbearbeitung\n\nSehr geehrte Damen und Herren,\n\nmit großem Interesse "
    "habe ich Ihre Anzeige gelesen. Derzeit arbeite ich bei der {company}. Sie erreichen mich "
    "unter {email} oder {phone}.\n\nViele Grüße\n{name}",
    # 4 invoice complaint
    "Reklamation Rechnung\n\nGuten Tag,\n\nmein Kundenkonto bei der {company} hat die "
    "Kundennummer {customer}. Die Abbuchung vom {date} ist doppelt erfolgt. Bitte erstatten Sie den Betrag "
    "auf {iban}.\n\n{name}\n{street}\n{city_line}",
    # 5 gym cancellation
    "Kündigung meiner Mitgliedschaft\n\nHiermit kündige ich meinen Vertrag (Mitgliedsnummer "
    "{customer}) fristgerecht zum {date}.\n\n{name}\n{street}, {city_line}\nE-Mail: {email}",
    # 6 note from a parent
    "Liebe Frau {last_name},\n\nmein Sohn {child} aus der Klasse 4b der {school} kann "
    "morgen leider nicht am Ausflug teilnehmen. Bei Fragen erreichen Sie mich unter {phone}."
    "\n\nHerzliche Grüße\n{name}",
    # 7 tradesman order
    "Auftrag Badsanierung\n\nTermin: {date}\nAdresse: {street}, {city_line}\nAnsprechperson "
    "vor Ort ist {name}, Telefon {phone}.",
    # 8 lost-property report
    "Fundsache\n\nAm {date} habe ich am Bahnhof eine Geldbörse mit dem Ausweis von {name} "
    "(geboren am {birth} in {birth_city}) gefunden und im Fundbüro abgegeben.",
    # 9 tax adviser
    "Hallo {first_name},\n\nanbei meine Unterlagen für die Steuererklärung. Meine "
    "Steuer-Identifikationsnummer lautet {taxid}. Arbeitgeber ist die {company}.\n\nBeste "
    "Grüße\n{name}\n{email}",
]

SLOT_TYPE = {"name": "NAME", "first_name": "NAME", "child": "NAME", "last_name": "NAME", "street": "LOCATION",
             "city_line": "LOCATION", "birth_city": "LOCATION", "phone": "CONTACT",
             "email": "CONTACT", "iban": "ID", "policy": "ID", "kvnr": "ID", "customer": "ID",
             "taxid": "ID", "date": "DATE", "birth": "DATE", "company": "ORG", "school": "ORG"}


def _values(fake, rng: random.Random) -> dict[str, str]:
    first, last = fake.first_name(), fake.last_name()
    other = fake.first_name()
    while other == first:  # the addressee is never the writer
        other = fake.first_name()
    return {
        "name": f"{first} {last}", "first_name": other, "last_name": fake.last_name(),
        "child": fake.first_name_male(),
        "street": f"{fake.street_name()} {rng.randint(1, 150)}", "city_line": f"{fake.postcode()} {fake.city()}",
        "birth_city": fake.city(), "phone": fake.phone_number(), "email": fake.free_email(),
        "iban": fake.iban(), "policy": f"VS-{rng.randint(10**7, 10**8 - 1)}",
        "kvnr": f"{rng.choice('ABCDEFGHKLMNPRSTVWZ')}{rng.randint(10**8, 10**9 - 1)}",
        "customer": str(rng.randint(10**5, 10**7)), "taxid": str(rng.randint(10**10, 10**11 - 1)),
        "date": fake.date_between("-2y", "today").strftime("%d.%m.%Y"),
        "birth": fake.date_of_birth(minimum_age=18, maximum_age=90).strftime("%d.%m.%Y"),
        "company": fake.company(), "school": f"{fake.last_name()}-Grundschule",
    }


def _fill(template: str, values: dict[str, str]) -> tuple[str, list[Span]]:
    text, spans, pos = "", [], 0
    for m in re.finditer(r"\{([a-z_]+)\}", template):
        text += template[pos:m.start()]
        value = values[m.group(1)]
        spans.append(Span(start=len(text), end=len(text) + len(value),
                          type=SLOT_TYPE[m.group(1)], text=value))
        text += value
        pos = m.end()
    return text + template[pos:], spans


def generate(n: int = 100, seed: int = 0) -> list[Doc]:
    from faker import Faker

    fake = Faker("de_DE")
    fake.seed_instance(seed)
    rng = random.Random(seed)
    docs = []
    for i in range(n):
        t = i % len(TEMPLATES)
        text, spans = _fill(TEMPLATES[t], _values(fake, rng))
        docs.append(Doc(id=f"t{t}-{i:03d}", text=text, lang="de", source="german", spans=spans))
    return docs


def save(docs: list[Doc], path: Path) -> None:
    path.write_text("".join(d.model_dump_json() + "\n" for d in docs), encoding="utf-8")


def load_german(path: Path) -> list[Doc]:
    return [Doc(**json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
