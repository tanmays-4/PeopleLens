# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Bronze: raw FEVS CSV -> Delta, every column as text
# MAGIC Upload the CSV to the volume first (see databricks/README.md). No internet access needed.

# COMMAND ----------
CATALOG, SCHEMA, VOLUME = "workspace", "peoplelens", "raw"
RAW = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/2024_OPM_FEVS_PRDF_rv20261007.csv"
EXPECTED_ROWS = 674207

bronze = spark.read.option("header", True).option("inferSchema", False).csv(RAW)
bronze.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.{SCHEMA}.bronze_fevs_2024")

n = spark.table(f"{CATALOG}.{SCHEMA}.bronze_fevs_2024").count()
assert n == EXPECTED_ROWS, f"row count {n} != {EXPECTED_ROWS}"
assert len(bronze.columns) == 96, f"expected 96 columns, got {len(bronze.columns)}"
print("bronze ok", n)
