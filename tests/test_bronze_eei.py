import pandas as pd
import pytest

from peoplelens.bronze import build_bronze, raw_shape
from peoplelens.constants import EEI_SUBINDICES
from peoplelens.eei import governmentwide_eei


def test_bronze_roundtrip_keeps_text(tmp_path, bronze):
    csv = tmp_path / "raw.csv"
    bronze.to_csv(csv, index=False)
    out = tmp_path / "bronze.parquet"
    build_bronze(csv, out)
    rows, header = raw_shape(csv)
    back = pd.read_parquet(out)
    assert rows == len(bronze) and header == list(bronze.columns) == list(back.columns)
    assert back["RandomID"].tolist() == bronze["RandomID"].tolist()


def test_eei_all_positive_is_100(silver):
    for items in EEI_SUBINDICES.values():
        for i in items:
            silver[i.lower()] = pd.array([5] * len(silver), dtype="Int8")
    eei = governmentwide_eei(silver)
    assert all(v == pytest.approx(100.0) for v in eei.values())


def test_eei_is_mean_of_subindices(silver):
    eei = governmentwide_eei(silver)
    subs = [eei[k] for k in EEI_SUBINDICES]
    assert eei["eei"] == pytest.approx(sum(subs) / 3)
