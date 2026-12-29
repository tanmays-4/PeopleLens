import pytest

from peoplelens.agent.sql_guard import MAX_ROWS, UnsafeSQL, guard


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM agency_intent; DROP TABLE agency_intent",
        "DROP TABLE agency_intent",
        "DELETE FROM segment_summary",
        "INSERT INTO agency_intent VALUES (1)",
        "UPDATE agency_intent SET n = 1",
        "SELECT * FROM silver",
        "SELECT * FROM read_parquet('data/silver/fevs_2024.parquet')",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT getenv('HOME')",
        "SELECT * FROM main.agency_intent",
        "COPY agency_intent TO 'x.csv'",
        "ATTACH 'x.db'",
        "PRAGMA database_list",
        "SELECT 1 UNION SELECT 2",
        "not sql at all ((",
        "SELECT * FROM agency_intent INTO x",
    ],
)
def test_rejects_unsafe(sql):
    with pytest.raises(UnsafeSQL):
        guard(sql)


def test_adds_limit():
    assert f"LIMIT {MAX_ROWS}" in guard("SELECT agency_code, n FROM agency_intent")


def test_caps_large_limit():
    assert f"LIMIT {MAX_ROWS}" in guard("SELECT n FROM agency_intent LIMIT 100000")


def test_keeps_small_limit_and_ctes():
    out = guard("WITH t AS (SELECT agency_code, n FROM agency_intent) SELECT * FROM t LIMIT 5")
    assert "LIMIT 5" in out
