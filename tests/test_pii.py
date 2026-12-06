"""PII detection in free text, redaction, pseudonymisation, masking and contact formats."""
import pandas as pd
import pytest

from dq_audit import k_anonymity, scan_columns
from dq_checks import (find_pii, is_valid_email, is_valid_phone_es, mask_email, mask_iban,
                       mask_phone, normalize_phone, pseudonymize, redact_text)


@pytest.mark.parametrize("text, kind", [
    ("Cliente pide contacto por email en ana.ruiz@gmail.com", "EMAIL"),
    ("Devolver llamada al 612345678", "PHONE"),
    ("Devolver llamada al +34 612 345 678", "PHONE"),
    ("Nuevo telefono 612 34 56 78, confirmar con el titular", "PHONE"),
    ("Cargo domiciliado en ES91 2100 0418 4502 0005 1332", "IBAN"),
    ("Cargo domiciliado en ES9121000418450200051332", "IBAN"),
    ("Verificado DNI 12345678Z en oficina", "DNI_NIE"),
    ("Verificado DNI X1234567L en oficina", "DNI_NIE"),
])
def test_find_pii_detects_each_type(text, kind):
    assert list(find_pii(text)) == [kind]


@pytest.mark.parametrize("text", [
    "Cliente interesado en hipoteca",
    "Llamar por la tarde",
    "Saldo de 1200 euros",
    "tok_0123456789abcdef",  # pseudonymised token must not look like PII
    "",
    None,
])
def test_find_pii_ignores_text_without_pii(text):
    assert find_pii(text) == {}


def test_iban_digits_are_not_reported_as_phones():
    assert find_pii("Cargo en ES91 2100 0418 4502 0005 1332") == {"IBAN": ["ES91 2100 0418 4502 0005 1332"]}


@pytest.mark.parametrize("text, expected", [
    ("Devolver llamada al 612345678", "Devolver llamada al [PHONE]"),
    ("Email ana.ruiz@gmail.com y DNI 12345678Z", "Email [EMAIL] y DNI [DNI_NIE]"),
    ("Cargo en ES91 2100 0418 4502 0005 1332", "Cargo en [IBAN]"),
    ("Llamar por la tarde", "Llamar por la tarde"),
])
def test_redact_text(text, expected):
    redacted = redact_text(text)
    assert redacted == expected
    assert find_pii(redacted) == {}


def test_pseudonymize_is_deterministic_and_salted():
    a = pseudonymize("12345678Z", "salt-1")
    assert a == pseudonymize(" 12345678z ", "salt-1")  # trimmed and upper-cased first
    assert a != pseudonymize("12345678Z", "salt-2")
    assert a.startswith("tok_") and len(a) == 20
    assert pd.isna(pseudonymize(None, "salt-1"))


@pytest.mark.parametrize("func, value, expected", [
    (mask_email, "lucia.garcia@gmail.com", "l***@gmail.com"),
    (mask_email, "not-an-email", "***"),
    (mask_phone, "+34 612 345 678", "*** *** 678"),
    (mask_iban, "ES91 2100 0418 4502 0005 1332", "ES91 **** **** **** **** 1332"),
])
def test_masking(func, value, expected):
    assert func(value) == expected


@pytest.mark.parametrize("value, normalised", [
    ("+34 612 34 56 78", "612345678"),
    ("0034612345678", "612345678"),
    ("(612) 345-678", "612345678"),
])
def test_normalize_phone(value, normalised):
    assert normalize_phone(value) == normalised


@pytest.mark.parametrize("value, valid", [
    ("612345678", True),
    ("912 34 56 78", True),
    ("+34 712 345 678", True),
    ("61234567", False),     # 8 digits
    ("6123456789", False),   # 10 digits
    ("512345678", False),    # Spanish numbers start with 6, 7, 8 or 9
])
def test_phone_format(value, valid):
    assert is_valid_phone_es(value) is valid


@pytest.mark.parametrize("value, valid", [
    ("lucia.garcia@gmail.com", True),
    (" Lucia.Garcia@Gmail.com ", True),
    ("lucia.garciagmail.com", False),   # missing @
    ("lucia..garcia@gmail.com", False),  # consecutive dots
    ("lucia@@gmail.com", False),        # double @
    ("lucia@gmail", False),             # no TLD
    ("lucia garcia@gmail.com", False),  # inner space
])
def test_email_format(value, valid):
    assert is_valid_email(value) is valid


def test_scan_columns_reports_pii_share(customers):
    frame = customers.assign(notes=pd.Series(["Llamar al 612345678", "sin datos", None], dtype="string"))
    scan = scan_columns(frame)
    assert scan.loc["notes", "PHONE"] == 50.0  # 1 of 2 non-null notes
    assert scan.loc["email", "EMAIL"] == 100.0
    assert "age" not in scan.index  # numeric columns are skipped


def test_k_anonymity():
    frame = pd.DataFrame({"age": [30, 30, 30, 45], "province": ["28", "28", "28", "08"]})
    assert k_anonymity(frame, ["age", "province"]) == {"unique_records_pct (k=1)": 25.0, "k_min": 1, "median_k": 3}
