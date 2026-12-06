"""Audit rules used by the notebook, packaged so they can be imported and tested.

Format validators, PII patterns and masking live in ``dq_checks``. This module
holds the dataset-level checks that the notebook applies to the CRM table:
profiling, completeness placeholders, duplicate matching, outliers, categorical
domains, cross-field business rules, the QA checklist and the evaluation of
the audit against the injected ground truth.

``collect_flags`` runs every record-level check in the same order as the
notebook and returns one row per flagged record and issue type.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from dq_checks import (PII_TEXT_PATTERNS, find_pii, normalize_email, normalize_phone,
                       normalize_text, validate)

# Fixed audit date so results are reproducible whenever the audit is re-run.
AUDIT_DATE = pd.Timestamp("2026-10-29")

TEXT_COLS = ["customer_id", "first_name", "last_name", "email", "phone", "dni", "iban",
             "postal_code", "signup_date", "notes"]

PLACEHOLDERS = {"unknown", "n/a", "na", "null", "none", "-", "?", ""}

DOMAINS = {
    "job": {"admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed",
            "services", "student", "technician", "unemployed", "unknown"},
    "marital": {"married", "single", "divorced"},
    "education": {"primary", "secondary", "tertiary", "unknown"},
    "default": {"yes", "no"}, "housing": {"yes", "no"}, "loan": {"yes", "no"}, "y": {"yes", "no"},
    "contact": {"cellular", "telephone", "unknown"},
    "month": {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"},
    "poutcome": {"success", "failure", "other", "unknown"},
}

# Attributes two records must share to be compared during fuzzy record matching.
BLOCK_KEYS = ["age", "job", "balance", "day", "month", "duration", "campaign"]

FLAG_COLUMNS = ["row_idx", "issue_type", "column"]


def load_dataset(path) -> pd.DataFrame:
    """Read the CRM file keeping identifiers, codes and dates as text."""
    return pd.read_csv(path, dtype={c: "string" for c in TEXT_COLS})


# ---------------------------------------------------------------- profiling
def profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Dtype, nulls, cardinality, inferred role and most frequent value per column."""
    rows = []
    for col in frame.columns:
        s = frame[col]
        unique = s.nunique(dropna=True)
        unique_pct = unique / max(s.notna().sum(), 1)
        if unique_pct > 0.95:
            role = "identifier"
        elif pd.api.types.is_numeric_dtype(s):
            role = "numeric"
        elif unique <= 25:
            role = "categorical"
        else:
            role = "free text / high-cardinality"
        rows.append({"column": col, "dtype": str(s.dtype), "non_null": int(s.notna().sum()),
                     "null_pct": round(100 * s.isna().mean(), 2), "unique": unique,
                     "unique_pct": round(100 * unique_pct, 2), "role": role,
                     "top_value": s.mode(dropna=True).iat[0], "top_freq_pct": round(100 * s.value_counts(normalize=True).iat[0], 2)})
    return pd.DataFrame(rows).set_index("column")


# ---------------------------------------------------------------- uniqueness
def _same(a, b):
    return float(pd.notna(a) and pd.notna(b) and a == b)


def score_candidate_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Fuzzy record matching: normalise, block on BLOCK_KEYS, score each pair.

    score = 0.4 * name similarity + 0.2 each for equal normalised email, phone, DNI.
    Pairs are labelled distinct (<= 0.6), manual review (<= 0.8) or duplicate.
    """
    cand = frame.copy()
    cand["name_norm"] = (cand["first_name"].map(normalize_text) + " " + cand["last_name"].map(normalize_text))
    cand["email_norm"] = cand["email"].map(normalize_email)
    cand["phone_norm"] = cand["phone"].map(normalize_phone)
    cand["dni_norm"] = cand["dni"].str.strip().str.upper()

    cand["block"] = cand[BLOCK_KEYS].astype(str).agg("|".join, axis=1)
    cand = cand[cand["block"].map(cand["block"].value_counts()) > 1]

    pairs = []
    for _, g in cand.groupby("block"):
        for i, j in combinations(g.index, 2):
            a, b = g.loc[i], g.loc[j]
            name_sim = fuzz.token_sort_ratio(a["name_norm"], b["name_norm"]) / 100
            score = (0.4 * name_sim + 0.2 * _same(a["email_norm"], b["email_norm"])
                     + 0.2 * _same(a["phone_norm"], b["phone_norm"]) + 0.2 * _same(a["dni_norm"], b["dni_norm"]))
            pairs.append({"row_a": i, "row_b": j, "id_a": a["customer_id"], "id_b": b["customer_id"],
                          "name_a": f"{a['first_name']} {a['last_name']}", "name_b": f"{b['first_name']} {b['last_name']}",
                          "name_sim": round(name_sim, 2), "score": round(score, 2)})
    pairs = pd.DataFrame(pairs, columns=["row_a", "row_b", "id_a", "id_b", "name_a", "name_b", "name_sim", "score"])
    pairs["decision"] = pd.cut(pairs["score"], [-0.01, 0.6, 0.8, 1.0], labels=["distinct", "manual review", "duplicate"])
    return pairs


def near_duplicate_mask(pairs: pd.DataFrame, n: int) -> np.ndarray:
    """Mark the record created later (higher customer_id) of every duplicate pair."""
    matched = pairs[pairs["decision"] == "duplicate"]
    dup_rows = np.where(matched["id_a"] > matched["id_b"], matched["row_a"], matched["row_b"])
    near_dup = np.zeros(n, dtype=bool)
    near_dup[dup_rows.astype(int)] = True
    return near_dup


# ---------------------------------------------------------------- outliers
def outlier_stats(s: pd.Series):
    """Return (IQR / Tukey-fence mask, robust z-score |z| > 3.5 mask)."""
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    iqr_mask = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
    mad = (s - s.median()).abs().median()
    robust_z = 0.6745 * (s - s.median()) / mad if mad else pd.Series(0, index=s.index)
    return iqr_mask, robust_z.abs() > 3.5


def extreme_values(df: pd.DataFrame) -> pd.Series:
    """Extreme but plausible values, flagged for manual review rather than removed."""
    return (df["balance"].abs() > df["balance"].quantile(0.999)) | (df["campaign"] > 30) | (df["previous"] > 50)


# ---------------------------------------------------------------- validity
def parse_signup_dates(dates: pd.Series):
    """Parse ISO dates, fall back to DD/MM/YYYY. Returns (parsed dates, non-ISO mask)."""
    signup_iso = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    non_iso = dates.notna() & signup_iso.isna()
    signup = signup_iso.fillna(pd.to_datetime(dates.where(non_iso), format="%d/%m/%Y", errors="coerce"))
    return signup, non_iso


def domain_violations(df: pd.DataFrame, domains=DOMAINS) -> dict:
    """{column: mask of values outside the allowed set}."""
    return {col: ~df[col].isin(allowed) for col, allowed in domains.items()}


def business_rules(df: pd.DataFrame, audit_date=AUDIT_DATE) -> dict:
    """Cross-field rules as {rule name: boolean Series}, True where the rule holds."""
    signup, _ = parse_signup_dates(df["signup_date"])
    future = signup > audit_date
    days_in_month = df["month"].map({"feb": 29, "apr": 30, "jun": 30, "sep": 30, "nov": 30}).fillna(31)
    return {
        "R01 age between 18 and 100": df["age"].between(18, 100),
        "R02 pdays = -1 <=> previous = 0": (df["pdays"] == -1) == (df["previous"] == 0),
        "R03 previously contacted => poutcome is known": ~((df["pdays"] != -1) & (df["poutcome"] == "unknown")),
        "R04 call duration > 0 seconds": df["duration"] > 0,
        "R05 campaign contacts >= 1": df["campaign"] >= 1,
        "R06 day is valid for the month": df["day"].between(1, 31) & (df["day"] <= days_in_month),
        "R07 postal code: 5 digits, province 01-52": df["postal_code"].str.fullmatch(r"\d{5}", na=False)
            & df["postal_code"].str[:2].astype(int).between(1, 52),
        "R08 signup_date <= audit date": ~future,
    }


# ---------------------------------------------------------------- privacy
def scan_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """% of non-null values in every text column that match each PII pattern."""
    rows = []
    for col in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[col]):
            continue
        s = frame[col].dropna().astype(str)
        hits = {k: round(100 * s.map(lambda v: bool(p.search(v))).mean(), 1) for k, p in PII_TEXT_PATTERNS.items()}
        rows.append({"column": col, **hits})
    return pd.DataFrame(rows).set_index("column")


def k_anonymity(frame, cols):
    """Share of records unique on the quasi-identifier combination (k = 1)."""
    sizes = frame.groupby(cols, dropna=False)[cols[0]].transform("size")
    return {"unique_records_pct (k=1)": round(100 * (sizes == 1).mean(), 1), "k_min": int(sizes.min()),
            "median_k": int(sizes.median())}


# ---------------------------------------------------------------- record-level flags
def _flag_frame(mask, issue_type, column) -> pd.DataFrame:
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    return pd.DataFrame({"row_idx": idx, "issue_type": issue_type, "column": column})


def collect_flags(df: pd.DataFrame, audit_date=AUDIT_DATE) -> pd.DataFrame:
    """Run every record-level check of the audit, in notebook order.

    Returns one row per (row_idx, issue_type, column). ``df`` must have a
    default RangeIndex, as returned by ``load_dataset``.
    """
    flags = []

    def add(mask, issue_type, column):
        flags.append(_flag_frame(mask, issue_type, column))

    # Completeness
    for col in ["email", "phone", "dni"]:
        add(df[col].isna(), "missing_value", col)

    # Uniqueness
    exact_dup = df.duplicated(keep="first")
    add(exact_dup, "exact_duplicate", "*")
    pairs = score_candidate_pairs(df.loc[~exact_dup])
    add(near_duplicate_mask(pairs, len(df)), "near_duplicate", "*")

    # Outliers
    add(extreme_values(df), "statistical_outlier", "balance/campaign/previous")

    # Identifier formats and checksums
    for col in ["email", "phone", "dni", "iban"]:
        invalid = validate(df[col], col).fillna(True) == False  # noqa: E712 (nullable boolean)
        add(invalid, "invalid_checksum" if col == "iban" else "invalid_format", col)

    # Dates
    signup, non_iso = parse_signup_dates(df["signup_date"])
    add(non_iso, "inconsistent_format", "signup_date")
    add(signup > audit_date, "future_date", "signup_date")

    # Categorical domains
    for col, bad in domain_violations(df).items():
        add(bad, "inconsistent_category", col)

    # Ranges and business rules
    rules = business_rules(df, audit_date)
    add(~rules["R01 age between 18 and 100"], "out_of_range", "age")
    add(~rules["R03 previously contacted => poutcome is known"], "business_rule", "poutcome")
    add(~rules["R04 call duration > 0 seconds"], "business_rule", "duration")

    # PII in free text
    add(df["notes"].map(find_pii).map(bool), "pii_in_free_text", "notes")

    return pd.concat(flags, ignore_index=True)


# ---------------------------------------------------------------- evaluation
def evaluate_detection(flagged: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Recall and precision per injected defect type, plus a TOTAL row."""
    t = truth[FLAG_COLUMNS].drop_duplicates()
    f = flagged[FLAG_COLUMNS].drop_duplicates()
    hits = t.merge(f, on=FLAG_COLUMNS)
    evaluation = pd.DataFrame({
        "injected": t.groupby("issue_type").size(),
        "flagged": f[f["issue_type"].isin(t["issue_type"])].groupby("issue_type").size(),
        "true_positives": hits.groupby("issue_type").size(),
    }).fillna(0).astype(int)
    evaluation["recall_pct"] = (100 * evaluation["true_positives"] / evaluation["injected"]).round(1)
    evaluation["precision_pct"] = (100 * evaluation["true_positives"] / evaluation["flagged"]).round(1)
    evaluation.loc["TOTAL"] = evaluation.sum(numeric_only=True)
    evaluation.loc["TOTAL", "recall_pct"] = round(100 * evaluation.loc["TOTAL", "true_positives"] / evaluation.loc["TOTAL", "injected"], 1)
    evaluation.loc["TOTAL", "precision_pct"] = round(100 * evaluation.loc["TOTAL", "true_positives"] / evaluation.loc["TOTAL", "flagged"], 1)
    return evaluation


def findings_not_injected(flagged: pd.DataFrame, truth: pd.DataFrame) -> pd.Series:
    """Flags whose issue type was never injected: issues in the original UCI data."""
    t = truth[FLAG_COLUMNS].drop_duplicates()
    f = flagged[FLAG_COLUMNS].drop_duplicates()
    return f[~f["issue_type"].isin(t["issue_type"])].groupby(["issue_type", "column"]).size().rename("records")


# ---------------------------------------------------------------- QA checklist
def run_qa_checklist(frame: pd.DataFrame, audit_date=AUDIT_DATE) -> pd.DataFrame:
    """Automated PASS/FAIL checklist with thresholds (see QA_CHECKLIST.md)."""
    n = len(frame)

    def pct(mask):
        return round(100 * np.asarray(mask, dtype=bool).sum() / n, 2)

    dates = pd.to_datetime(frame["signup_date"], format="%Y-%m-%d", errors="coerce")
    checks = [
        ("Completeness", "email null %", pct(frame["email"].isna()), 1.0),
        ("Completeness", "dni null %", pct(frame["dni"].isna()), 0.0),
        ("Completeness", "'unknown' placeholders in job/education %",
         pct((frame[["job", "education"]] == "unknown").any(axis=1)), 5.0),
        ("Uniqueness", "exact duplicate rows %", pct(frame.duplicated()), 0.0),
        ("Uniqueness", "duplicate customer_id %", pct(frame["customer_id"].duplicated()), 0.0),
        ("Uniqueness", "duplicate normalised DNI %", pct(frame["dni"].str.upper().duplicated() & frame["dni"].notna()), 0.0),
        ("Validity", "invalid email %", pct(validate(frame["email"], "email").fillna(True) == False), 0.5),  # noqa: E712
        ("Validity", "invalid phone %", pct(validate(frame["phone"], "phone").fillna(True) == False), 0.5),  # noqa: E712
        ("Validity", "invalid DNI %", pct(validate(frame["dni"], "dni").fillna(True) == False), 0.0),  # noqa: E712
        ("Validity", "invalid IBAN checksum %", pct(validate(frame["iban"], "iban").fillna(True) == False), 0.0),  # noqa: E712
        ("Validity", "age outside 18-100 %", pct(~frame["age"].between(18, 100)), 0.0),
        ("Validity", "signup_date non-ISO or unparseable %", pct(frame["signup_date"].notna() & dates.isna()), 0.0),
        ("Validity", "signup_date in the future %", pct(dates > audit_date), 0.0),
        ("Consistency", "categorical values outside domain %",
         pct(np.column_stack([~frame[c].isin(v) for c, v in DOMAINS.items()]).any(axis=1)), 0.0),
        ("Consistency", "previously contacted with unknown outcome %",
         pct((frame["pdays"] != -1) & (frame["poutcome"] == "unknown")), 0.0),
        ("Privacy", "free-text notes containing PII %", pct(frame["notes"].map(find_pii).map(bool)), 0.0),
    ]
    out = pd.DataFrame(checks, columns=["dimension", "check", "value_pct", "threshold_pct"])
    out["status"] = np.where(out["value_pct"] <= out["threshold_pct"], "PASS", "FAIL")
    return out
