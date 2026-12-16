"""Internal document format shared by every loader, system and metric."""

from typing import Literal

from pydantic import BaseModel

TYPES = ("NAME", "LOCATION", "ORG", "DATE", "ID", "CONTACT", "DEMOGRAPHIC", "NUMBER", "OTHER")

# TAB entity types -> placeholder types
TAB_TYPE = {"PERSON": "NAME", "CODE": "ID", "LOC": "LOCATION", "ORG": "ORG", "DATETIME": "DATE",
            "DEM": "DEMOGRAPHIC", "QUANTITY": "NUMBER", "MISC": "OTHER"}

# ai4privacy labels -> placeholder types (labels not listed fall back via map_ai4p)
AI4P_TYPE = {
    "GIVENNAME": "NAME", "SURNAME": "NAME", "TITLE": "NAME", "USERNAME": "NAME",
    "STREET": "LOCATION", "BUILDINGNUM": "LOCATION", "CITY": "LOCATION", "ZIPCODE": "LOCATION",
    "STATE": "LOCATION", "COUNTY": "LOCATION", "SECONDARYADDRESS": "LOCATION",
    "EMAIL": "CONTACT", "TELEPHONENUM": "CONTACT", "URL": "CONTACT", "IPADDRESS": "CONTACT",
    "IDCARDNUM": "ID", "DRIVERLICENSENUM": "ID", "SOCIALNUM": "ID", "TAXNUM": "ID",
    "PASSPORTNUM": "ID", "CREDITCARDNUMBER": "ID", "ACCOUNTNUM": "ID", "IBAN": "ID",
    "DATE": "DATE", "TIME": "DATE", "DATEOFBIRTH": "DATE",
    "AGE": "DEMOGRAPHIC", "SEX": "DEMOGRAPHIC", "GENDER": "DEMOGRAPHIC",
}


def map_ai4p(label: str) -> str:
    """Placeholder type for an ai4privacy label; unknown number/card/account labels are IDs."""
    if label in AI4P_TYPE:
        return AI4P_TYPE[label]
    if any(k in label for k in ("NUM", "CARD", "ACCOUNT", "IBAN")):
        return "ID"
    return "OTHER"


class Span(BaseModel):
    start: int
    end: int
    type: str
    text: str
    identifier: Literal["DIRECT", "QUASI"] | None = None  # TAB only


class Doc(BaseModel):
    id: str
    text: str
    lang: str
    source: str
    spans: list[Span] = []
    annotator: str | None = None  # TAB: one Doc per (document, annotator)
