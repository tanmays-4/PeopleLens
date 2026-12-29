"""Read the FEVS codebook workbook into simple lookups."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class Codebook:
    """Item text plus value labels, agency names and work-unit names."""

    items: pd.DataFrame  # columns: variable, item_text, index, dimension
    value_labels: dict[str, dict[str, str]]  # variable -> code -> label
    agencies: dict[str, str]
    level1: dict[str, str]


def _clean(s: object) -> str:
    """Strip whitespace from a cell, mapping NaN to ''."""
    return "" if pd.isna(s) else str(s).strip()


def _labels(df: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Build variable -> {response value -> response label}."""
    out: dict[str, dict[str, str]] = {}
    for row in df.itertuples(index=False):
        var, code, label = _clean(row[0]), _clean(row[2]), _clean(row[3])
        if var and code:
            out.setdefault(var, {})[code] = label
    return out


def _code_names(df: pd.DataFrame) -> dict[str, str]:
    return {_clean(c): _clean(n) for c, n in zip(df["CODE"], df["NAME"], strict=True)}


def load_codebook(path: Path) -> Codebook:
    """Parse the five sheets of the 2024 PRDF codebook."""
    sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    survey = sheets["Survey Items"]
    demo = sheets["Demographics"]

    items = (
        survey.rename(
            columns={
                "VARIABLE": "variable",
                "ITEM TEXT": "item_text",
                "INDEX": "index",
                "PERFORMANCE DIMENSION": "dimension",
            }
        )[["variable", "item_text", "index", "dimension"]]
        .drop_duplicates("variable")
        .map(_clean)
        .reset_index(drop=True)
    )
    items["dimension"] = items["dimension"].str.removeprefix("Performance Dimension: ")

    labels = _labels(survey) | _labels(demo)
    return Codebook(
        items=items,
        value_labels=labels,
        agencies=_code_names(sheets["Agency Variable"]),
        level1=_code_names(sheets["LEVEL1 Variable"]),
    )
