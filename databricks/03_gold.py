# Databricks notebook source
# MAGIC %md
# MAGIC # 03 Gold: the same aggregate SQL as the local pipeline, run as Spark SQL
# MAGIC Queries come from `assets/gold_queries.json`, generated from `src/peoplelens/gold.py`
# MAGIC and transpiled from DuckDB to Databricks SQL with sqlglot.

# COMMAND ----------
import json

from pyspark.sql import functions as F

CATALOG, SCHEMA, VOLUME = "workspace", "peoplelens", "raw"
MIN_N = 10
queries = json.loads(
    dbutils.fs.head(f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/gold_queries.json", 10_000_000)
)
spark.table(f"{CATALOG}.{SCHEMA}.silver_fevs_2024").createOrReplaceTempView("silver")
spark.sql(queries.pop("items_long")).createOrReplaceTempView("items_long")

for name, sql in queries.items():
    df = spark.sql(sql).filter(F.col("n") >= MIN_N)  # small-group rule, same as local
    if "n_intent" in df.columns:
        small = F.col("n_intent") < MIN_N
        for c in [
            c
            for c in df.columns
            if c.startswith("pct_") and ("leave" in c or c == "pct_any_intent")
        ] + ["n_eff_intent"]:
            df = df.withColumn(c, F.when(small, None).otherwise(F.col(c)))
    if name == "driver_scores":
        df = df.filter((F.col("n_leavers") >= MIN_N) & (F.col("n_stayers") >= MIN_N))
    df.write.mode("overwrite").format("delta").option("overwriteSchema", True).saveAsTable(
        f"{CATALOG}.{SCHEMA}.gold_{name}"
    )
    print(name, df.count())
