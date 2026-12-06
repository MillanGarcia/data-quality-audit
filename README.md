# Customer Data Quality Audit

[![tests](https://github.com/MillanGarcia/data-quality-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/MillanGarcia/data-quality-audit/actions/workflows/tests.yml)

End-to-end **data quality review** of a 45,661-record customer dataset (banking CRM), in Python: profiling, completeness, duplicate detection with fuzzy record matching, outlier analysis, format and business-rule validation, **PII detection and anonymisation**, and a prioritised **issue log**. It follows the workflow a Data Quality / Data Reviewer would apply before data is used for analytics or **AI model training**.

➡️ **[Open the notebook](notebooks/data_quality_audit.ipynb)** (all outputs rendered on GitHub)

![Issue summary](reports/figures/issue_summary.png)

## Objective

Answer the question *"Can this dataset be trusted and safely used to train a model?"* by:

1. Measuring quality across six dimensions: **completeness, uniqueness, validity, consistency, accuracy and privacy**, plus ML-readiness checks.
2. Documenting every finding with severity, probable root cause and recommendation.
3. Producing an anonymised version of the data and a reusable QA checklist.
4. Measuring the audit's own detection rate against a ground truth of known defects.

## Dataset

| | |
|---|---|
| Base data | [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-full.csv`): 45,211 real customers of a Portuguese bank, 17 attributes (demographics, balance, loans, campaign contacts, subscription target). Moro, S., Rita, P., & Cortez, P. (2014), CC BY 4.0 |
| Synthetic PII | Spanish names, emails, phones, DNI/NIE (valid check letter), IBAN (valid mod-97), postal codes and signup dates generated with **Faker** (`es_ES`), plus a free-text `notes` field. **All personal data is fake.** |
| Injected defects | 5,040 defects at controlled rates (nulls, malformed identifiers, invalid checksums, out-of-range ages, future and non-ISO dates, inconsistent categories, PII pasted into notes, 150 exact and 300 near-duplicate customers), logged as ground truth in `data/generated/injected_errors.csv` |

The generation is deterministic (`seed=42`): `python src/build_dataset.py` rebuilds exactly the same file.

## Methodology

| Step | Techniques |
|---|---|
| **Profiling** | dtypes, null %, cardinality-based role detection (identifier / categorical / free text), descriptive stats, distributions |
| **Completeness** | explicit nulls + *hidden* nulls (`"unknown"` placeholders, `-1` sentinels) |
| **Uniqueness** | exact duplicates, primary-key check, **fuzzy record matching**: normalisation → blocking on 7 attributes (1.04 billion candidate pairs reduced to 300) → RapidFuzz name similarity + identifier agreement score |
| **Outliers** | IQR (Tukey) and robust z-score (median/MAD); plausible extremes flagged for review, impossible values treated as validity errors |
| **Validity & consistency** | regex for email/phone, DNI/NIE mod-23 check letter, IBAN ISO 13616 mod-97 checksum, date parsing, categorical domains, 8 cross-field business rules |
| **ML-readiness** | class imbalance, target leakage (`duration`) |
| **PII** | regex scanning of every text column and free text, column classification (direct vs quasi-identifiers), k-anonymity re-identification risk, anonymisation (drop / salted SHA-256 pseudonymisation / masking / generalisation / redaction) with verification re-scan |
| **Reporting** | issue log (CSV + Markdown), record-level flag export, PASS/FAIL QA checklist |

## Key findings

* **22 issues logged** (1 critical, 10 high, 7 medium, 4 low); **5,146 records (11.3 %) flagged** at record level → [`reports/issue_log.md`](reports/issue_log.md)
* **Critical (privacy):** 900 free-text notes contained PII (387 phones, 183 IBANs, 174 emails, 156 DNIs). Redacted with typed placeholders, e.g. `Devolver llamada al [PHONE]`.
* **Uniqueness:** 150 exact duplicate rows breaking the `customer_id` primary key, and 300 customers re-registered under a new ID with typos, accent/case changes and different phone formats, all found by fuzzy matching.
* **Validity:** 250 malformed emails, 200 invalid phones, 150 DNIs with a wrong check letter, 120 IBANs failing the checksum, 30 impossible ages (‑1, 0, 150, 199, 999), 40 signup dates in the future.
* **Hidden missing data:** `poutcome` is 82 % `"unknown"` and `contact` 29 %. These are nulls in disguise and must not be used as categories.
* **Issues in the original UCI data** (not injected): 5 customers contacted before with no recorded outcome, 3 calls with 0-second duration, and implausible extremes such as **275 previous contacts** for one customer.
* **ML-readiness:** 11.7 % positive class (imbalanced), and `duration` is a **target leak** (subscription rate goes from 1.1 % in the shortest-call quartile to 29.5 % in the longest, but duration is only known after the call).
* **Re-identification risk:** 97.6 % of records are unique on *age + postal code + job*; after generalising to 5-year age bands and province, this drops to **1.9 %**. The anonymised export has **0 residual PII matches**.
* **Detection evaluation:** all **5,040 / 5,040 injected defects were detected (100 % recall, 100 % precision)**. This validates the rules for the defect classes modelled; unknown defect types are covered by profiling and outlier review, which surfaced the extra findings above.

## Repository structure

```
├── notebooks/data_quality_audit.ipynb   # the audit (executed, with outputs)
├── src/
│   ├── dq_checks.py                     # reusable validators, PII patterns, masking/pseudonymisation
│   ├── dq_audit.py                      # dataset-level rules used by the notebook (duplicates, outliers, business rules, checklist)
│   └── build_dataset.py                 # builds the dataset: UCI + synthetic PII + injected defects
├── tests/                               # pytest suite (run in CI on every push)
├── data/raw/bank-full.csv               # original UCI file
├── reports/
│   ├── issue_log.csv / issue_log.md     # prioritised issue log
│   ├── flagged_records.csv              # one row per flagged record and issue type
│   ├── qa_checklist_results.csv         # PASS/FAIL results of the automated checklist
│   └── figures/
├── QA_CHECKLIST.md                      # reusable QA checklist
├── requirements.txt
└── requirements-dev.txt                 # requirements + pytest
```

`data/generated/` (audit input and ground truth) and `data/processed/` (anonymised output) are recreated when the notebook runs.

## How to run

Requires Python 3.10+.

```bash
git clone https://github.com/MillanGarcia/data-quality-audit.git
cd data-quality-audit
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/data_quality_audit.ipynb
```

The first run generates `data/generated/crm_customers.csv` automatically. To re-execute headless:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/data_quality_audit.ipynb
```

## Testing

The validation rules are covered by a **pytest** suite (184 tests) that runs on every push via GitHub Actions.

| File | What it checks |
|---|---|
| `test_identifiers.py` | DNI/NIE and IBAN checksums with equivalence partitions and boundary values: valid values, wrong check letter / check digits, lengths one below and one above the limit, wrong prefix or country, empty and null input |
| `test_business_rules.py` | Each business rule R01–R08 with violating and boundary values (age 17/18/100/101, 29 Feb vs 30 Feb, province 00/01/52/53, signup on vs after the audit date), date parsing and categorical domains |
| `test_pii.py` | PII detection in free text, redaction, pseudonymisation, masking, email/phone formats, k-anonymity |
| `test_records.py` | Small DataFrame fixtures: each defect raises exactly one flag, exact and fuzzy duplicates, outlier thresholds, QA checklist PASS/FAIL |
| `test_injected_defects.py` | End-to-end on the full dataset: all 5,040 injected defects detected with 100 % recall and precision per type, the 117 findings in the original UCI data, and module output identical to the published `reports/` |

```bash
pip install -r requirements-dev.txt
pytest
```

The end-to-end tests rebuild `data/generated/` with `src/build_dataset.py` if it is missing.

## Author

**Millán García Mata** · [GitHub](https://github.com/MillanGarcia)
