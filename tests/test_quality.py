import pytest

from peoplelens.quality import DataQualityError, check_bronze, check_gold, check_silver


def test_clean_silver_passes(silver):
    report = check_silver(silver)
    assert report["rows"] == len(silver)


def test_zero_weight_fails(silver):
    silver.loc[0, "weight"] = 0.0
    with pytest.raises(DataQualityError, match="weights"):
        check_silver(silver)


def test_out_of_range_item_fails(silver):
    silver.loc[0, "q1"] = 9
    with pytest.raises(DataQualityError, match="outside 1-5"):
        check_silver(silver)


def test_duplicate_id_fails(silver):
    silver.loc[1, "respondent_id"] = silver.loc[0, "respondent_id"]
    with pytest.raises(DataQualityError, match="duplicate respondent_id"):
        check_silver(silver)


def test_bronze_row_mismatch_fails(bronze):
    with pytest.raises(DataQualityError, match="row count"):
        check_bronze(bronze, len(bronze) + 1, list(bronze.columns))


def test_gold_small_group_fails():
    import pandas as pd

    with pytest.raises(DataQualityError, match="n < 10"):
        check_gold({"t": pd.DataFrame({"n": [5], "pct_x": [50.0]})}, min_n=10)
