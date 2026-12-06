"""End-to-end: run every check on the full generated dataset and compare with the ground truth.

build_dataset.py injects 5,040 known defects (seed 42) and logs them in
injected_errors.csv. The audit must find all of them, raise no extra flags of
those types, and report the same findings as the published reports.
"""
import pandas as pd
import pytest

from conftest import ROOT
from dq_audit import collect_flags, evaluate_detection, findings_not_injected, run_qa_checklist

INJECTED_PER_TYPE = {
    "missing_value": 2400, "pii_in_free_text": 900, "invalid_format": 600, "inconsistent_format": 300,
    "near_duplicate": 300, "inconsistent_category": 200, "exact_duplicate": 150, "invalid_checksum": 120,
    "future_date": 40, "out_of_range": 30,
}


@pytest.fixture(scope="module")
def audit(audit_data):
    df, truth = audit_data
    return df, truth, collect_flags(df)


def test_dataset_shape(audit_data):
    df, truth = audit_data
    assert df.shape == (45_661, 27)
    assert len(truth) == 5_040
    assert truth["issue_type"].value_counts().to_dict() == INJECTED_PER_TYPE


def test_every_injected_defect_is_detected(audit):
    _, truth, flags = audit
    key = ["row_idx", "issue_type", "column"]
    missed = truth[key].merge(flags[key], how="left", indicator=True).query("_merge == 'left_only'")
    assert missed.empty, f"{len(missed)} injected defects not detected:\n{missed.head()}"


@pytest.mark.parametrize("issue_type", sorted(INJECTED_PER_TYPE))
def test_recall_and_precision_per_defect_type(audit, issue_type):
    _, truth, flags = audit
    row = evaluate_detection(flags, truth).loc[issue_type]
    assert row["injected"] == INJECTED_PER_TYPE[issue_type]
    assert row["true_positives"] == row["injected"] == row["flagged"]
    assert row["recall_pct"] == row["precision_pct"] == 100.0


def test_findings_in_the_original_data(audit):
    """Issues the audit finds that were never injected: they come from the UCI data itself."""
    _, truth, flags = audit
    extra = findings_not_injected(flags, truth)
    assert extra.to_dict() == {
        ("business_rule", "duration"): 3,
        ("business_rule", "poutcome"): 5,
        ("statistical_outlier", "balance/campaign/previous"): 109,
    }
    assert extra.sum() == 117


def test_flags_match_published_report(audit):
    """Regression: module output equals reports/flagged_records.csv produced by the notebook."""
    df, _, flags = audit
    flags = flags.copy()
    flags.insert(1, "customer_id", df["customer_id"].iloc[flags["row_idx"]].values)
    expected = pd.read_csv(ROOT / "reports" / "flagged_records.csv")
    pd.testing.assert_frame_equal(flags.astype(str), expected.astype(str))


def test_qa_checklist_matches_published_report(audit):
    df, _, _ = audit
    expected = pd.read_csv(ROOT / "reports" / "qa_checklist_results.csv")
    pd.testing.assert_frame_equal(run_qa_checklist(df).astype(str), expected.astype(str))
