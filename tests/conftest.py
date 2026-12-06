import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from dq_audit import load_dataset  # noqa: E402

DATA = ROOT / "data" / "generated" / "crm_customers.csv"
TRUTH = ROOT / "data" / "generated" / "injected_errors.csv"


def make_customers(**overrides) -> pd.DataFrame:
    """A small, fully valid customer table; override columns to inject defects."""
    base = {
        "customer_id": ["C000001", "C000002", "C000003"],
        "first_name": ["Lucía", "Javier", "Marta"],
        "last_name": ["García López", "Pérez Ruiz", "Sanz Gil"],
        "email": ["lucia.garcia@gmail.com", "javier.perez@hotmail.com", "marta.sanz@yahoo.es"],
        "phone": ["612345678", "+34 712 345 678", "912 34 56 78"],
        "dni": ["12345678Z", "00000000T", "X0000000T"],
        "iban": ["ES9121000418450200051332", "ES91 2100 0418 4502 0005 1332", "ES8200000000000000000000"],
        "postal_code": ["28001", "08001", "41001"],
        "signup_date": ["2020-01-15", "2018-06-30", "2026-10-29"],
        "age": [35, 18, 100],
        "job": ["admin.", "technician", "retired"],
        "marital": ["married", "single", "divorced"],
        "education": ["secondary", "tertiary", "primary"],
        "default": ["no", "no", "yes"],
        # Two equal maxima: |balance| > p99.9 is a relative rule, so a single max would be an outlier.
        "balance": [1200, 1200, -50],
        "housing": ["yes", "no", "no"],
        "loan": ["no", "no", "yes"],
        "contact": ["cellular", "telephone", "unknown"],
        "day": [5, 28, 31],
        "month": ["may", "feb", "jan"],
        "duration": [120, 300, 45],
        "campaign": [1, 2, 3],
        "pdays": [-1, 90, 180],
        "previous": [0, 2, 1],
        "poutcome": ["unknown", "success", "failure"],
        "y": ["no", "yes", "no"],
        "notes": [None, "Cliente interesado en hipoteca", "Llamar por la tarde"],
    }
    base.update(overrides)
    frame = pd.DataFrame(base)
    text_cols = ["customer_id", "first_name", "last_name", "email", "phone", "dni", "iban",
                 "postal_code", "signup_date", "notes"]
    return frame.astype({c: "string" for c in text_cols})


@pytest.fixture
def customers() -> pd.DataFrame:
    return make_customers()


@pytest.fixture(scope="session")
def audit_data():
    """The full generated dataset and its ground truth (rebuilt deterministically if missing)."""
    if not DATA.exists() or not TRUTH.exists():
        subprocess.run([sys.executable, str(SRC / "build_dataset.py")], check=True, cwd=ROOT)
    return load_dataset(DATA), pd.read_csv(TRUTH)
