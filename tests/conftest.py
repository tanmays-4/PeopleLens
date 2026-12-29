"""Shared fixtures built from synthetic data (no real survey data needed)."""

import pandas as pd
import pytest
from fixtures.synthetic import make_bronze, make_codebook

from peoplelens.codebook import Codebook
from peoplelens.silver import build_silver


@pytest.fixture
def codebook() -> Codebook:
    return make_codebook()


@pytest.fixture
def bronze() -> pd.DataFrame:
    return make_bronze()


@pytest.fixture
def silver(bronze: pd.DataFrame, codebook: Codebook) -> pd.DataFrame:
    return build_silver(bronze, codebook)


@pytest.fixture
def gold_dir(tmp_path, silver, codebook):
    """Synthetic gold tables (incl. tiny model_drivers / ownership_gaps) in a temp folder."""
    from peoplelens import ownership
    from peoplelens.gold import build_gold

    for name, df in build_gold(silver, codebook, 10).items():
        df.to_parquet(tmp_path / f"{name}.parquet", index=False)
    pd.DataFrame(
        [
            {
                "segment_type": "all",
                "segment_value": "All respondents",
                "rank": 1,
                "feature": "q70",
                "item_text": "Text of Q70",
                "mean_abs_shap": 0.5,
                "direction": "x",
                "n": 300,
            }
        ]
    ).to_parquet(tmp_path / "model_drivers.parquet")
    old = ownership.N_BOOT_CLUSTER
    ownership.N_BOOT_CLUSTER = 3
    _, table = ownership.run_analysis(silver, n_boot=3)
    ownership.N_BOOT_CLUSTER = old
    table.to_parquet(tmp_path / "ownership_gaps.parquet", index=False)
    return tmp_path


@pytest.fixture
def toolbox(gold_dir):
    from peoplelens.agent import gold_db
    from peoplelens.agent.tools import Toolbox

    return Toolbox(gold_db.connect(gold_dir))
