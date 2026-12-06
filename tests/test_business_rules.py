"""Cross-field business rules R01-R08, date parsing and categorical domains."""
import pandas as pd
import pytest

from conftest import make_customers
from dq_audit import AUDIT_DATE, business_rules, domain_violations, parse_signup_dates

R01 = "R01 age between 18 and 100"
R02 = "R02 pdays = -1 <=> previous = 0"
R03 = "R03 previously contacted => poutcome is known"
R04 = "R04 call duration > 0 seconds"
R05 = "R05 campaign contacts >= 1"
R06 = "R06 day is valid for the month"
R07 = "R07 postal code: 5 digits, province 01-52"
R08 = "R08 signup_date <= audit date"


def first_row(**changes) -> pd.DataFrame:
    """The valid fixture with the first customer modified."""
    frame = make_customers()
    for col, value in changes.items():
        frame.loc[0, col] = value
    return frame


def violated(frame) -> set:
    return {name for name, ok in business_rules(frame).items() if not ok.iloc[0]}


def test_valid_customers_pass_every_rule(customers):
    rules = business_rules(customers)
    assert len(rules) == 8
    assert all(ok.all() for ok in rules.values())


@pytest.mark.parametrize("changes, rule", [
    # R01: age range, boundaries at 18 and 100
    ({"age": 17}, R01),
    ({"age": 101}, R01),
    ({"age": 0}, R01),
    ({"age": -1}, R01),
    ({"age": 999}, R01),
    # R02: pdays = -1 (never contacted) if and only if previous = 0
    ({"pdays": -1, "previous": 3}, R02),
    # R03: contacted before but outcome unknown (also breaks R02's "previous = 0" side)
    ({"pdays": 30, "previous": 1, "poutcome": "unknown"}, R03),
    # R04: call duration must be positive
    ({"duration": 0}, R04),
    # R05: at least one contact in the campaign
    ({"campaign": 0}, R05),
    # R06: day must exist in the month
    ({"day": 0}, R06),
    ({"day": 32}, R06),
    ({"day": 30, "month": "feb"}, R06),
    ({"day": 31, "month": "apr"}, R06),
    ({"day": 31, "month": "nov"}, R06),
    # R07: 5-digit postal code with province 01-52
    ({"postal_code": "00999"}, R07),
    ({"postal_code": "53001"}, R07),
    ({"postal_code": "2800"}, R07),
    ({"postal_code": "280011"}, R07),
    # R08: signup not after the audit date
    ({"signup_date": "2026-10-30"}, R08),
    ({"signup_date": "30/10/2026"}, R08),
])
def test_rule_violation_is_detected(changes, rule):
    assert rule in violated(first_row(**changes))


@pytest.mark.parametrize("changes", [
    {"age": 18},
    {"age": 100},
    {"pdays": -1, "previous": 0, "poutcome": "unknown"},
    {"pdays": 30, "previous": 1, "poutcome": "other"},
    {"duration": 1},
    {"campaign": 1},
    {"day": 29, "month": "feb"},
    {"day": 30, "month": "jun"},
    {"day": 31, "month": "dec"},
    {"postal_code": "01001"},
    {"postal_code": "52001"},
    {"signup_date": "2026-10-29"},
    {"signup_date": "29/10/2026"},
])
def test_boundary_values_are_accepted(changes):
    assert violated(first_row(**changes)) == set()


def test_parse_signup_dates_mixed_formats():
    dates = pd.Series(["2024-03-01", "01/03/2024", None, "2024-13-45"], dtype="string")
    parsed, non_iso = parse_signup_dates(dates)
    assert parsed.iloc[0] == parsed.iloc[1] == pd.Timestamp("2024-03-01")
    assert non_iso.tolist() == [False, True, False, True]
    assert parsed.iloc[2:].isna().all()


def test_audit_date_is_fixed():
    assert AUDIT_DATE == pd.Timestamp("2026-10-29")


@pytest.mark.parametrize("column, value, out_of_domain", [
    ("marital", "married", False),
    ("marital", "Married", True),
    ("marital", "MARRIED", True),
    ("marital", " married ", True),
    ("education", "Tertiary", True),
    ("month", "sept", True),
    ("y", "maybe", True),
    ("poutcome", "unknown", False),
])
def test_categorical_domains(column, value, out_of_domain):
    frame = first_row(**{column: value})
    assert bool(domain_violations(frame)[column].iloc[0]) is out_of_domain
