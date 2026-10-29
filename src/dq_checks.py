"""Reusable data quality checks: format validators, PII detection and masking.

All validators are vectorised over pandas Series and return a boolean Series
(True = valid). Missing values are returned as <NA> so completeness and
validity can be reported separately.
"""
import hashlib
import re

import pandas as pd

DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"

EMAIL_RE = re.compile(
    r"^[A-Za-z0-9_%+-]+(\.[A-Za-z0-9_%+-]+)*@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$"
)
DNI_RE = re.compile(r"^([XYZ]?\d{7,8})([A-Z])$")
PHONE_ES_RE = re.compile(r"^[6789]\d{8}$")
IBAN_ES_RE = re.compile(r"^ES\d{22}$")

# Patterns used to find PII inside free text. Order matters: IBANs are
# redacted first so their digit groups are not re-read as phone numbers.
PII_TEXT_PATTERNS = {
    "IBAN": re.compile(r"\bES\d{2}(?:\s?\d{4}){5}\b"),
    "EMAIL": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "DNI_NIE": re.compile(r"\b[XYZ]?\d{7,8}[A-Za-z]\b"),
    "PHONE": re.compile(
        r"(?<![\w+])(?:\+34\s?)?[6789]\d{2}(?:\s?\d{3}\s?\d{3}|\s\d{2}\s\d{2}\s\d{2})(?!\d)"
    ),
}


def _apply(series: pd.Series, func) -> pd.Series:
    out = series.map(lambda v: func(v) if pd.notna(v) else pd.NA)
    return out.astype("boolean")


# ---------------------------------------------------------------- normalisers
def normalize_phone(value):
    """Strip separators and the +34 / 0034 prefix: '+34 612 34 56 78' -> '612345678'."""
    if pd.isna(value):
        return value
    digits = re.sub(r"[\s().-]", "", str(value))
    digits = re.sub(r"^(\+34|0034)", "", digits)
    return digits


def normalize_email(value):
    if pd.isna(value):
        return value
    return str(value).strip().lower()


def normalize_text(value):
    """Lower-case, trim and remove accents (for fuzzy name matching)."""
    import unicodedata

    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKD", str(value).strip().lower())
    return "".join(c for c in value if not unicodedata.combining(c))


# ---------------------------------------------------------------- validators
def is_valid_email(value: str) -> bool:
    return bool(EMAIL_RE.match(str(value).strip()))


def is_valid_phone_es(value: str) -> bool:
    return bool(PHONE_ES_RE.match(normalize_phone(value)))


def is_valid_dni(value: str) -> bool:
    """Spanish DNI / NIE with check-letter verification (mod 23)."""
    m = DNI_RE.match(str(value).strip().upper())
    if not m:
        return False
    number, letter = m.groups()
    number = number.replace("X", "0").replace("Y", "1").replace("Z", "2")
    if len(number) != 8:
        return False
    return DNI_LETTERS[int(number) % 23] == letter


def is_valid_iban_es(value: str) -> bool:
    """Spanish IBAN with ISO 13616 mod-97 checksum."""
    iban = re.sub(r"\s", "", str(value)).upper()
    if not IBAN_ES_RE.match(iban):
        return False
    rearranged = iban[4:] + iban[:4]
    numeric = "".join(str(int(c, 36)) for c in rearranged)
    return int(numeric) % 97 == 1


def iban_check_digits(country: str, bban: str) -> str:
    numeric = "".join(str(int(c, 36)) for c in bban + country + "00")
    return f"{98 - int(numeric) % 97:02d}"


def validate(series: pd.Series, kind: str) -> pd.Series:
    funcs = {
        "email": is_valid_email,
        "phone": is_valid_phone_es,
        "dni": is_valid_dni,
        "iban": is_valid_iban_es,
    }
    return _apply(series, funcs[kind])


# ---------------------------------------------------------------- PII
def find_pii(text) -> dict:
    """Return {pii_type: [matches]} found in a free-text value."""
    found = {}
    if pd.isna(text):
        return found
    remaining = str(text)
    for kind, pattern in PII_TEXT_PATTERNS.items():
        matches = pattern.findall(remaining)
        if matches:
            found[kind] = matches
            remaining = pattern.sub(" ", remaining)
    return found


def redact_text(text):
    """Replace every PII match in free text with a typed placeholder, e.g. [EMAIL]."""
    if pd.isna(text):
        return text
    text = str(text)
    for kind, pattern in PII_TEXT_PATTERNS.items():
        text = pattern.sub(f"[{kind}]", text)
    return text


def pseudonymize(value, salt: str) -> str:
    """Deterministic salted SHA-256 token: same input -> same token, keeps joins possible."""
    if pd.isna(value):
        return value
    # The "tok_" prefix keeps tokens from being re-read as phone numbers or DNIs.
    return "tok_" + hashlib.sha256((salt + str(value).strip().upper()).encode()).hexdigest()[:16]


def mask_email(value):
    if pd.isna(value) or "@" not in str(value):
        return value if pd.isna(value) else "***"
    local, domain = str(value).strip().split("@", 1)
    return f"{local[0]}***@{domain}"


def mask_phone(value):
    if pd.isna(value):
        return value
    digits = normalize_phone(value)
    return "*** *** " + digits[-3:]


def mask_iban(value):
    if pd.isna(value):
        return value
    iban = re.sub(r"\s", "", str(value))
    return iban[:4] + " **** **** **** **** " + iban[-4:]
