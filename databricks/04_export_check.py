# Databricks notebook source
# MAGIC %md
# MAGIC # 04 Export gold for the local comparison
# MAGIC Writes each gold table as one CSV into the volume. Download the folder and run
# MAGIC `uv run python scripts/compare_databricks.py data/databricks_export` locally.

# COMMAND ----------
CATALOG, SCHEMA, VOLUME = "workspace", "peoplelens", "raw"
dbutils.fs.mkdirs(f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/export")
for name in [
    "agency_engagement",
    "agency_intent",
    "unit_summary",
    "segment_summary",
    "item_scores",
    "driver_scores",
]:
    df = spark.table(f"{CATALOG}.{SCHEMA}.gold_{name}").toPandas()
    df.to_csv(f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/export/{name}.csv", index=False)
    print(name, len(df))
