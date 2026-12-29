"""Allow exactly one read-only SELECT over gold tables, with a row limit. Reject the rest."""

import sqlglot
from sqlglot import exp

from peoplelens.agent.gold_db import GOLD_TABLES

MAX_ROWS = 200
BLOCKED_FUNCTIONS = (
    "read_",
    "glob",
    "getenv",
    "current_setting",
    "query",
    "scan",
    "copy",
    "load",
    "install",
    "attach",
    "pragma",
    "file",
    "http",
    "s3",
)


class UnsafeSQL(ValueError):
    """Raised when SQL is not a single safe SELECT on gold tables."""


def guard(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Validate SQL and return it rewritten with a LIMIT of at most max_rows."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQL(f"could not parse SQL: {e}") from e
    if len(statements) != 1:
        raise UnsafeSQL("exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, exp.Select):
        raise UnsafeSQL(f"only SELECT is allowed, got {tree.key.upper()}")
    for node in tree.walk():
        if isinstance(
            node,
            exp.Into
            | exp.Command
            | exp.Insert
            | exp.Delete
            | exp.Update
            | exp.Drop
            | exp.Create
            | exp.Alter
            | exp.Copy,
        ):
            raise UnsafeSQL("statement contains a write or command")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if not isinstance(table.this, exp.Identifier) or table.args.get("db"):
            raise UnsafeSQL("table functions and qualified names are not allowed")
        if name not in GOLD_TABLES and name not in ctes:
            raise UnsafeSQL(f"table '{table.name}' is not a gold table")
    for fn in tree.find_all(exp.Func):
        fname = (fn.name if isinstance(fn, exp.Anonymous) else fn.sql_name()).lower()
        if any(fname.startswith(b) or b in fname for b in BLOCKED_FUNCTIONS):
            raise UnsafeSQL(f"function '{fname}' is not allowed")
    limit = tree.args.get("limit")
    current = None
    if limit is not None:
        try:
            current = int(limit.expression.name)
        except (AttributeError, ValueError):
            current = None
    if current is None or current > max_rows:
        tree = tree.limit(max_rows)
    return tree.sql(dialect="duckdb")
