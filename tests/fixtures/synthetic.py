"""Small synthetic FEVS-shaped data so tests and CI never need the real file."""

import numpy as np
import pandas as pd

from peoplelens.codebook import Codebook
from peoplelens.constants import DEMOGRAPHICS, LIKERT_ITEMS, MULTI_SELECT_ITEMS, TARGET_RAW

AGENCIES = {"AA": "Agency A", "BB": "Agency B"}
LEVEL1 = {"AA01": "Unit A1", "AAZZ": "All Other Agency A", "BB01": "Unit B1"}
DEMO_LABELS = {
    "DRNO": {"A": "Group A", "B": "Group B", "C": "Group C", "D": "Other"},
    "DHISP": {"A": "Yes", "B": "No"},
    "DDIS": {"A": "Yes", "B": "No"},
    "DAGEGRP": {"A": "Under 40", "B": "40 or Older"},
    "DSUPER": {"A": "Non-Supervisor/Team Leader", "B": "Supervisor/Manager/Executive"},
    "DFEDTEN": {"A": "Ten years or fewer", "B": "Eleven to 20 years", "C": "More than 20 years"},
    "DSEX": {"A": "Male", "B": "Female"},
    "DMIL": {"A": "Military Service", "B": "No Prior Military Service"},
    "DLEAVING": {
        "A": "No",
        "B": "Yes, other",
        "C": "Yes, to take another job within the Federal Government",
        "D": "Yes, to take another job outside the Federal Government",
    },
    "Q91": {
        "1": "Teleworks frequently",
        "2": "Teleworks infrequently",
        "3": "Does not telework",
        "4": "Chooses not to telework",
    },
}


def header() -> list[str]:
    return [
        "RandomID",
        "POSTWT",
        "agency",
        "level1",
        *LIKERT_ITEMS,
        *MULTI_SELECT_ITEMS,
        "Q91",
        *DEMOGRAPHICS,
        TARGET_RAW,
    ]


def make_codebook() -> Codebook:
    items = pd.DataFrame(
        {
            "variable": LIKERT_ITEMS,
            "item_text": [f"Text of {v}" for v in LIKERT_ITEMS],
            "index": "",
            "dimension": "",
        }
    )
    return Codebook(items=items, value_labels=DEMO_LABELS, agencies=AGENCIES, level1=LEVEL1)


def make_bronze(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """All-text bronze-like frame with blanks and 'X' values sprinkled in."""
    rng = np.random.default_rng(seed)
    units = rng.choice(list(LEVEL1), size=n)
    df = pd.DataFrame(
        {
            "RandomID": [str(100000 + i) for i in range(n)],
            "POSTWT": rng.uniform(0.7, 5.0, n).round(4).astype(str),
            "agency": [u[:2] for u in units],
            "level1": units,
        }
    )
    for item in LIKERT_ITEMS:
        vals = rng.choice(
            ["1", "2", "3", "4", "5", "", "X"], size=n, p=[0.08, 0.12, 0.2, 0.35, 0.2, 0.03, 0.02]
        )
        df[item] = vals
    for item in MULTI_SELECT_ITEMS:
        df[item] = rng.choice(["0", "1"], size=n)
    df["Q91"] = rng.choice(["1", "2", "3", "4", ""], size=n)
    for raw in DEMOGRAPHICS:
        codes = list(DEMO_LABELS[raw])
        p = [0.9 / len(codes)] * len(codes) + [0.1]  # 10% blank, like masked answers
        df[raw] = rng.choice([*codes, ""], size=n, p=p)
    df[TARGET_RAW] = rng.choice(["A", "B", "C", "D", ""], size=n, p=[0.55, 0.12, 0.17, 0.1, 0.06])
    return df[header()]
