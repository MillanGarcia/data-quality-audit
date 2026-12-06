"""Checksum validators: equivalence partitions and boundary values.

DNI/NIE: 8 digits (NIE: X/Y/Z + 7 digits) + check letter = DNI_LETTERS[number % 23].
IBAN (ES): "ES" + 2 check digits + 20-digit BBAN, valid when mod-97 == 1.
"""
import numpy as np
import pandas as pd
import pytest

from dq_checks import DNI_LETTERS, iban_check_digits, is_valid_dni, is_valid_iban_es, validate

VALID_IBAN = "ES9121000418450200051332"


# ---------------------------------------------------------------- DNI / NIE
@pytest.mark.parametrize("value", [
    "12345678Z",      # typical DNI
    "00000000T",      # lower bound of the number range (0 % 23 = 0 -> T)
    "99999999R",      # upper bound of the number range
    "00000023T",      # 23 % 23 wraps back to the first letter
    "X0000000T",      # NIE prefix X -> 0
    "Y1234567X",      # NIE prefix Y -> 1
    "Z1234567R",      # NIE prefix Z -> 2
    "12345678z",      # lower-case letter is normalised
    "  12345678Z  ",  # surrounding whitespace is stripped
])
def test_dni_valid(value):
    assert is_valid_dni(value)


@pytest.mark.parametrize("value", [
    "12345678A",      # wrong check letter
    "00000000R",      # wrong check letter at the lower bound
    "X0000000R",      # NIE with wrong check letter
])
def test_dni_wrong_check_letter(value):
    assert not is_valid_dni(value)


@pytest.mark.parametrize("value", [
    "1234567L",       # 7 digits without NIE prefix (one below the boundary)
    "123456789Z",     # 9 digits (one above the boundary)
    "X12345678Z",     # NIE with 8 digits after the prefix
    "12345678",       # no letter
    "Z",              # letter only
    "A1234567Z",      # invalid NIE prefix
    "1234 5678Z",     # internal space
    "12345678ZZ",     # two letters
])
def test_dni_wrong_length_or_format(value):
    assert not is_valid_dni(value)


@pytest.mark.parametrize("value", ["", "   ", None])
def test_dni_empty(value):
    assert not is_valid_dni(value)


@pytest.mark.parametrize("number", [0, 1, 22, 23, 12345678, 99999999])
def test_dni_every_other_letter_is_rejected(number):
    correct = DNI_LETTERS[number % 23]
    for letter in DNI_LETTERS:
        assert is_valid_dni(f"{number:08d}{letter}") is (letter == correct)


# ---------------------------------------------------------------- IBAN (ES)
@pytest.mark.parametrize("value", [
    VALID_IBAN,
    "ES91 2100 0418 4502 0005 1332",  # grouped in blocks of 4
    "es9121000418450200051332",       # lower-case country code
    "ES8200000000000000000000",       # all-zero BBAN
])
def test_iban_valid(value):
    assert is_valid_iban_es(value)


@pytest.mark.parametrize("value", [
    "ES9021000418450200051332",  # check digits off by one
    "ES0021000418450200051332",  # check digits 00
    "ES9921000418450200051332",  # check digits 99
    "ES9121000418450200051333",  # last BBAN digit changed
    "ES9112000418450200051332",  # two adjacent digits transposed
])
def test_iban_wrong_checksum(value):
    assert not is_valid_iban_es(value)


@pytest.mark.parametrize("value", [
    VALID_IBAN[:-1],                 # 23 characters (one below the boundary)
    VALID_IBAN + "0",                # 25 characters (one above the boundary)
    "ES91",                          # country + check digits only
    "DE89370400440532013000",        # valid German IBAN: not a Spanish one
    "FR9121000418450200051332",      # wrong country code
    "ES91210004184502000513A2",      # letter inside the BBAN
])
def test_iban_wrong_length_or_format(value):
    assert not is_valid_iban_es(value)


@pytest.mark.parametrize("value", ["", "   ", None])
def test_iban_empty(value):
    assert not is_valid_iban_es(value)


@pytest.mark.parametrize("bban", ["21000418450200051332", "00000000000000000000", "99999999999999999999"])
def test_iban_check_digits_round_trip(bban):
    assert is_valid_iban_es("ES" + iban_check_digits("ES", bban) + bban)


# ---------------------------------------------------------------- nulls in Series
@pytest.mark.parametrize("kind, valid, invalid", [
    ("dni", "12345678Z", "12345678A"),
    ("iban", VALID_IBAN, "ES9021000418450200051332"),
    ("email", "ana.ruiz@gmail.com", "ana.ruiz@gmail"),
    ("phone", "+34 612 345 678", "512345678"),
])
def test_validate_keeps_nulls_separate_from_invalid(kind, valid, invalid):
    """Missing values are <NA>, not False, so completeness and validity are reported apart."""
    result = validate(pd.Series([valid, invalid, None, np.nan], dtype="object"), kind)
    assert str(result.dtype) == "boolean"
    assert result.iloc[:2].tolist() == [True, False]
    assert result.iloc[2:].isna().all()
