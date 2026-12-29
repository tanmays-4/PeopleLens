"""Silver: typed, cleaned respondent-level table with readable names and targets."""

import numpy as np
import pandas as pd

from peoplelens.codebook import Codebook
from peoplelens.constants import (
    CONSTRUCT_BANDS,
    CONSTRUCT_MIN_ANSWERED,
    CONSTRUCTS,
    DEMOGRAPHICS,
    LEAVE_ANY_CODES,
    LEAVE_GOV_CODES,
    LIKERT_ITEMS,
    MULTI_SELECT_ITEMS,
    TARGET_RAW,
    TELEWORK_ITEM,
)

MISSING_CODES = {"", "X"}  # blank = not answered; X = Do Not Know / No Basis to Judge


def to_item(s: pd.Series) -> pd.Series:
    """Convert a raw text item to a nullable small integer; blank and 'X' become missing."""
    s = s.astype("string").str.strip()
    s = s.mask(s.isin(MISSING_CODES))
    return pd.to_numeric(s, errors="raise").astype("Int8")


def to_label(s: pd.Series, labels: dict[str, str]) -> pd.Series:
    """Map raw codes to codebook labels; unknown or blank codes become missing."""
    return s.astype("string").str.strip().map(labels).astype("string")


def construct_score(df: pd.DataFrame, items: list[str]) -> pd.Series:
    """Mean of answered items, if at least CONSTRUCT_MIN_ANSWERED of them were answered."""
    block = df[[i.lower() for i in items]].astype("float")
    answered = block.notna().sum(axis=1)
    score = block.mean(axis=1)
    return score.where(answered >= np.ceil(CONSTRUCT_MIN_ANSWERED * len(items)))


def band(score: pd.Series) -> pd.Series:
    """Assign low / mid / high bands fixed in constants.CONSTRUCT_BANDS."""
    out = pd.Series(pd.NA, index=score.index, dtype="string")
    for name, lo, hi in CONSTRUCT_BANDS:
        out[(score >= lo) & (score < hi)] = name
    return out


def leaving_targets(raw: pd.Series) -> pd.DataFrame:
    """Build the two binary targets from DLEAVING (A/B/C/D); blank stays missing."""
    code = raw.astype("string").str.strip()
    answered = code.isin({"A", "B", "C", "D"})
    any_leave = code.isin(LEAVE_ANY_CODES).astype("Int8").where(answered)
    leave_gov = code.isin(LEAVE_GOV_CODES).astype("Int8").where(answered)
    return pd.DataFrame({"any_intent_to_leave": any_leave, "leave_government": leave_gov})


def build_silver(bronze: pd.DataFrame, cb: Codebook) -> pd.DataFrame:
    """Turn the all-text bronze table into a typed, readable respondent table."""
    out = pd.DataFrame(
        {
            "respondent_id": bronze["RandomID"].astype("string"),
            "weight": pd.to_numeric(bronze["POSTWT"], errors="raise").astype("float64"),
            "agency_code": bronze["agency"].astype("string"),
            "agency_name": bronze["agency"].map(cb.agencies).astype("string"),
            "level1_code": bronze["level1"].astype("string"),
            "level1_name": bronze["level1"].map(cb.level1).astype("string"),
        }
    )
    for item in LIKERT_ITEMS + MULTI_SELECT_ITEMS:
        out[item.lower()] = to_item(bronze[item].fillna(""))
    out["telework"] = to_label(bronze[TELEWORK_ITEM], cb.value_labels[TELEWORK_ITEM])
    for raw, name in DEMOGRAPHICS.items():
        out[name] = to_label(bronze[raw], cb.value_labels[raw])
    out["leaving_reason"] = to_label(bronze[TARGET_RAW], cb.value_labels[TARGET_RAW])
    out = pd.concat([out, leaving_targets(bronze[TARGET_RAW])], axis=1)
    for name, items in CONSTRUCTS.items():
        out[f"{name}_score"] = construct_score(out, items)
        out[f"{name}_band"] = band(out[f"{name}_score"])
    return out
