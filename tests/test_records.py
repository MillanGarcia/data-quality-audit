"""Record-level checks on small DataFrames: completeness, duplicates, outliers, checklist."""
import numpy as np
import pandas as pd
import pytest

from conftest import make_customers
from dq_audit import (collect_flags, extreme_values, near_duplicate_mask, outlier_stats,
                      run_qa_checklist, score_candidate_pairs)


def flagged_types(frame) -> set:
    flags = collect_flags(frame)
    return set(zip(flags["issue_type"], flags["column"]))


def test_clean_fixture_raises_no_flags(customers):
    assert collect_flags(customers).empty


@pytest.mark.parametrize("column, value, expected", [
    ("email", None, ("missing_value", "email")),
    ("phone", None, ("missing_value", "phone")),
    ("dni", None, ("missing_value", "dni")),
    ("email", "lucia.garcia@gmail", ("invalid_format", "email")),
    ("phone", "51234567", ("invalid_format", "phone")),
    ("dni", "12345678A", ("invalid_format", "dni")),
    ("iban", "ES9021000418450200051332", ("invalid_checksum", "iban")),
    ("signup_date", "15/01/2020", ("inconsistent_format", "signup_date")),
    ("signup_date", "2027-01-01", ("future_date", "signup_date")),
    ("marital", "Married", ("inconsistent_category", "marital")),
    ("age", 150, ("out_of_range", "age")),
    ("duration", 0, ("business_rule", "duration")),
    ("notes", "Devolver llamada al 612345678", ("pii_in_free_text", "notes")),
])
def test_single_defect_is_flagged_once(column, value, expected):
    frame = make_customers()
    frame.loc[1, column] = value
    flags = collect_flags(frame)
    assert set(zip(flags["issue_type"], flags["column"])) == {expected}
    assert flags["row_idx"].tolist() == [1]


def test_missing_value_is_not_also_reported_as_invalid():
    frame = make_customers(dni=pd.Series([None, None, None], dtype="string"))
    assert flagged_types(frame) == {("missing_value", "dni")}


def test_exact_duplicate_flags_only_the_second_copy(customers):
    frame = pd.concat([customers, customers.iloc[[0]]], ignore_index=True)
    flags = collect_flags(frame)
    assert flags[flags["issue_type"] == "exact_duplicate"]["row_idx"].tolist() == [3]


@pytest.fixture
def near_duplicate_pair(customers) -> pd.DataFrame:
    """Customer C000001 re-registered as C000004 with a typo, a new email format and lower-case DNI."""
    copy = customers.iloc[[0]].copy()
    copy["customer_id"] = "C000004"
    copy["first_name"] = "Lcuía"
    copy["email"] = " LUCIA.GARCIA@GMAIL.COM "
    copy["phone"] = "+34 612 34 56 78"
    copy["dni"] = "12345678z"
    return pd.concat([customers, copy], ignore_index=True)


def test_near_duplicate_is_matched(near_duplicate_pair):
    pairs = score_candidate_pairs(near_duplicate_pair)
    assert len(pairs) == 1  # blocking leaves a single candidate pair
    pair = pairs.iloc[0]
    assert (pair["row_a"], pair["row_b"]) == (0, 3)
    assert pair["decision"] == "duplicate"
    # the record created later (higher customer_id) is the one flagged
    assert near_duplicate_mask(pairs, len(near_duplicate_pair)).tolist() == [False, False, False, True]


@pytest.mark.parametrize("same_fields, decision", [
    (["email", "phone", "dni"], "duplicate"),
    (["email", "phone"], "manual review"),
    ([], "distinct"),
])
def test_match_decision_depends_on_shared_identifiers(customers, same_fields, decision):
    other = customers.iloc[[0]].copy()
    other["customer_id"] = "C000004"
    for col, new in {"email": "otra.persona@gmail.com", "phone": "699999999", "dni": "00000023T"}.items():
        if col not in same_fields:
            other[col] = new
    pairs = score_candidate_pairs(pd.concat([customers, other], ignore_index=True))
    assert pairs.iloc[0]["decision"] == decision


def test_different_blocking_attributes_are_never_compared(customers):
    other = customers.iloc[[0]].copy()
    other["customer_id"] = "C000004"
    other["balance"] = 1201
    assert score_candidate_pairs(pd.concat([customers, other], ignore_index=True)).empty


def test_outlier_stats():
    s = pd.Series([10, 11, 12, 11, 10, 12, 11, 500])
    iqr_mask, z_mask = outlier_stats(s)
    assert iqr_mask.tolist() == [False] * 7 + [True]
    assert z_mask.tolist() == [False] * 7 + [True]


def test_outlier_stats_constant_series_has_no_robust_outliers():
    _, z_mask = outlier_stats(pd.Series([5, 5, 5, 5]))
    assert not z_mask.any()


@pytest.mark.parametrize("column, value, extreme", [
    ("campaign", 30, False),
    ("campaign", 31, True),
    ("previous", 50, False),
    ("previous", 51, True),
])
def test_extreme_value_thresholds(column, value, extreme):
    frame = make_customers()
    frame.loc[0, column] = value
    assert bool(extreme_values(frame).iloc[0]) is extreme


def test_qa_checklist_passes_on_clean_data(customers):
    result = run_qa_checklist(customers)
    assert len(result) == 16
    assert (result["status"] == "PASS").all()


def test_qa_checklist_fails_on_defects(customers):
    frame = customers.copy()
    frame.loc[0, "iban"] = "ES9021000418450200051332"
    frame.loc[1, "notes"] = "DNI 12345678Z"
    result = run_qa_checklist(frame).set_index("check")
    assert result.loc["invalid IBAN checksum %", "status"] == "FAIL"
    assert np.isclose(result.loc["invalid IBAN checksum %", "value_pct"], 33.33)
    assert result.loc["free-text notes containing PII %", "status"] == "FAIL"
    assert (result.drop(["invalid IBAN checksum %", "free-text notes containing PII %"])["status"] == "PASS").all()
