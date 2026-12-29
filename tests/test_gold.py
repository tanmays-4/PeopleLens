import duckdb
import pandas as pd
import pytest

from peoplelens.config import MIN_GROUP_N
from peoplelens.gold import build_gold, pct_positive


def test_weighted_percent_positive_by_hand():
    df = pd.DataFrame(
        {"q1": pd.array([5, 4, 2, None], dtype="Int8"), "weight": [1.0, 3.0, 4.0, 100.0]}
    )
    con = duckdb.connect()
    con.register("t", df)
    got = con.sql(f"SELECT {pct_positive('q1')} FROM t").fetchall()[0][0]
    assert got == pytest.approx(100 * 4 / 8)  # missing answer excluded from the denominator


def test_gold_rows_respect_min_n(silver, codebook):
    gold = build_gold(silver, codebook, MIN_GROUP_N)
    for name, df in gold.items():
        assert (df["n"] >= MIN_GROUP_N).all(), name


def test_small_groups_are_dropped(silver, codebook):
    silver.loc[:4, "sex"] = "Rare group"  # 5 respondents
    gold = build_gold(silver, codebook, MIN_GROUP_N)
    seg = gold["segment_summary"]
    assert "Rare group" not in set(seg["segment_value"])


def test_overall_row_matches_direct_calc(silver, codebook):
    gold = build_gold(silver, codebook, MIN_GROUP_N)
    seg = gold["segment_summary"]
    row = seg[(seg.agency_code == "ALL") & (seg.segment_type == "all")].iloc[0]
    s = silver.dropna(subset=["any_intent_to_leave"])
    direct = 100 * (s.weight * s.any_intent_to_leave.astype(float)).sum() / s.weight.sum()
    assert row["pct_any_intent"] == pytest.approx(direct)
    assert row["n"] == len(silver)
