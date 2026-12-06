# Data Quality QA Checklist

Reusable checklist for reviewing a tabular customer / business dataset before it is used for analytics or AI model training. The automated version of the checks marked ⚙ is `run_qa_checklist()` in `src/dq_audit.py`, run in the notebook (section 11); results are exported to `reports/qa_checklist_results.csv`.

## 1. Intake & profiling
- [ ] Source, owner, extraction date and row count are documented and match the delivery note
- [ ] Data types are as expected (IDs, codes and postal codes stored as text, not numbers)
- [ ] Cardinality per column reviewed: identifiers, categoricals, free text, constant columns
- [ ] Distributions of numeric columns reviewed (min / max / percentiles / histograms)
- [ ] Target / label distribution reviewed (class imbalance)

## 2. Completeness
- [ ] ⚙ Explicit nulls per column below agreed threshold (mandatory fields: 0 %)
- [ ] ⚙ Hidden nulls detected: placeholder strings (`unknown`, `N/A`, empty, whitespace) and sentinel numbers (`-1`, `999`)
- [ ] Record-level completeness: every record has at least one contact channel / key attribute

## 3. Uniqueness
- [ ] ⚙ No exact duplicate rows
- [ ] ⚙ Primary key (`customer_id`) is unique
- [ ] ⚙ Natural keys (normalised DNI, email, phone) are unique
- [ ] Fuzzy record matching run (normalise → block → score → threshold) and borderline pairs sent to manual review

## 4. Validity
- [ ] ⚙ Email format
- [ ] ⚙ Phone format (country rules, after normalisation)
- [ ] ⚙ National ID with check digit (DNI/NIE mod 23)
- [ ] ⚙ IBAN with mod-97 checksum
- [ ] ⚙ Numeric ranges (e.g. age 18–100, counts ≥ 0)
- [ ] ⚙ Dates parse with one explicit format and are not in the future

## 5. Consistency
- [ ] ⚙ Categorical values belong to the allowed domain (casing, whitespace, synonyms)
- [ ] One canonical storage format per field (dates ISO 8601, phones E.164)
- [ ] ⚙ Cross-field business rules hold (e.g. contacted before ⇒ outcome recorded)

## 6. Accuracy & anomalies
- [ ] Statistical outliers flagged (IQR and robust z-score) and reviewed with the business owner
- [ ] Impossible values separated from plausible extremes; decision recorded (fix / cap / keep)

## 7. Privacy (PII)
- [ ] PII inventory: every column classified as direct identifier, quasi-identifier or non-PII
- [ ] ⚙ Free-text fields scanned for PII (emails, phones, IDs, IBANs)
- [ ] Treatment applied per column (drop / pseudonymise / mask / generalise / redact)
- [ ] Re-identification risk on quasi-identifiers measured (k-anonymity) after generalisation
- [ ] Re-scan of the anonymised output returns zero PII matches
- [ ] Salt / keys for pseudonymisation stored outside the code

## 8. ML-readiness
- [ ] No target leakage (features only known after the outcome are excluded)
- [ ] Class imbalance documented, stratified splits planned
- [ ] Duplicates removed *before* train/test split (prevents leakage between splits)

## 9. Reporting
- [ ] Every finding logged with ID, dimension, records affected, severity, probable root cause and recommendation
- [ ] Record-level flags exported so owners can fix the source
- [ ] Severity scale applied consistently:
  - **Critical** – privacy / compliance exposure, must be fixed before any use
  - **High** – breaks keys, identity or model validity
  - **Medium** – degrades analysis; fix in pipeline
  - **Low** – cosmetic or plausible-but-unusual, review only
