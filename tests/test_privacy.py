import pandas as pd
import pytest

from peoplelens.agent.privacy import DisclosureLedger, PrivacyError, hide_small_groups


def test_hides_groups_under_10():
    df = pd.DataFrame({"segment_value": ["a", "b"], "n": [9, 10], "pct_any_intent": [1.0, 2.0]})
    out, hidden = hide_small_groups(df)
    assert hidden == 1 and out["segment_value"].tolist() == ["b"]


def test_any_count_column_counts():
    df = pd.DataFrame({"n": [500], "n_low": [4], "adj_gap_pts": [3.0]})
    out, hidden = hide_small_groups(df)
    assert hidden == 1 and out.empty


def test_metric_without_n_is_refused():
    with pytest.raises(PrivacyError):
        hide_small_groups(pd.DataFrame({"pct_any_intent": [30.0]}))


def test_differencing_blocked():
    """Parent has 100; showing children of 50 and 45 would reveal a group of 5."""
    ledger = DisclosureLedger()
    ledger.set_parents({("segment", "AA", "sex"): 100})
    rows = pd.DataFrame(
        {
            "agency_code": ["AA", "AA"],
            "segment_type": ["sex", "sex"],
            "segment_value": ["Male", "Female"],
            "n": [50, 45],
            "pct_any_intent": [30.0, 40.0],
        }
    )
    out, hidden = ledger.filter(rows)
    assert hidden == 1 and out["segment_value"].tolist() == ["Male"]


def test_differencing_blocked_across_queries():
    ledger = DisclosureLedger()
    ledger.set_parents({("agency", "ALL"): 1000})
    first = pd.DataFrame({"agency_code": ["AA"], "n": [600]})
    second = pd.DataFrame({"agency_code": ["BB"], "n": [395]})
    assert ledger.filter(first)[1] == 0
    assert ledger.filter(second)[1] == 1  # 1000 - 600 - 395 = 5 would be revealed


def test_large_remainder_allowed():
    ledger = DisclosureLedger()
    ledger.set_parents({("agency", "ALL"): 1000})
    out, hidden = ledger.filter(pd.DataFrame({"agency_code": ["AA", "BB"], "n": [600, 300]}))
    assert hidden == 0 and len(out) == 2
