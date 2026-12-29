import pandas as pd

from peoplelens.silver import band, construct_score, leaving_targets, to_item


def test_blank_and_x_become_missing():
    out = to_item(pd.Series(["1", "5", "", "X", " 3 "]))
    assert out.tolist()[:2] == [1, 5]
    assert out.isna().tolist() == [False, False, True, True, False]


def test_targets_follow_codebook_codes():
    t = leaving_targets(pd.Series(["A", "B", "C", "D", None]))
    assert t["any_intent_to_leave"].tolist()[:4] == [0, 1, 1, 1]
    assert t["leave_government"].tolist()[:4] == [0, 0, 0, 1]
    assert t.iloc[4].isna().all()


def test_construct_needs_half_of_items():
    df = pd.DataFrame(
        {"q25": [4, 4, None], "q66": [2, None, None], "q67": [None, None, 5]}, dtype="Int8"
    )
    s = construct_score(df, ["Q25", "Q66", "Q67"])
    assert s.iloc[0] == 3.0  # 2 of 3 answered
    assert s.iloc[1:].isna().all()  # only 1 of 3 answered


def test_band_edges():
    b = band(pd.Series([1.0, 2.99, 3.0, 3.99, 4.0, 5.0, None]))
    assert b.tolist()[:6] == ["low", "low", "mid", "mid", "high", "high"]
    assert pd.isna(b.iloc[6])


def test_silver_has_readable_columns(silver):
    for col in [
        "respondent_id",
        "weight",
        "agency_name",
        "sex",
        "age_group",
        "any_intent_to_leave",
        "autonomy_score",
        "coaching_band",
    ]:
        assert col in silver.columns
    assert silver["q13"].dropna().between(1, 5).all()
