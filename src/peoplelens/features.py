"""Model features and the fixed train / validation / test split."""

import pandas as pd
from sklearn.model_selection import train_test_split

from peoplelens.constants import DEMOGRAPHICS, LIKERT_ITEMS, MULTI_SELECT_ITEMS

SEED = 42
TARGETS = ["any_intent_to_leave", "leave_government"]
NUMERIC = [c.lower() for c in LIKERT_ITEMS + MULTI_SELECT_ITEMS]
CATEGORICAL = ["agency_code", "telework", *DEMOGRAPHICS.values()]
NOT_REPORTED = "Not reported"


def model_frame(silver: pd.DataFrame) -> pd.DataFrame:
    """Rows with an answered leaving question; features typed for modelling."""
    df = silver.dropna(subset=["any_intent_to_leave"]).reset_index(drop=True)
    out = df[["respondent_id", "weight", *TARGETS]].copy()
    for t in TARGETS:
        out[t] = out[t].astype(int)
    for c in NUMERIC:
        out[c] = df[c].astype("float32")
    for c in CATEGORICAL:
        out[c] = df[c].astype("object").fillna(NOT_REPORTED).astype("category")
    return out


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """60/20/20 split, stratified on the main target, fixed seed."""
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df["any_intent_to_leave"], random_state=SEED
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest["any_intent_to_leave"], random_state=SEED
    )
    return {"train": train, "val": val, "test": test}


def features(df: pd.DataFrame) -> pd.DataFrame:
    return df[NUMERIC + CATEGORICAL]
