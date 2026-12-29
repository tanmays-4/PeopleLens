# Databricks notebook source
# MAGIC %md
# MAGIC # 02 Silver: typed, cleaned, readable names, targets, construct scores
# MAGIC Mirrors `src/peoplelens/silver.py`. Labels come from `assets/codebook_labels.json`
# MAGIC (generated locally by `scripts/export_databricks_assets.py` and uploaded to the volume).

# COMMAND ----------
import json

from pyspark.sql import functions as F

CATALOG, SCHEMA, VOLUME = "workspace", "peoplelens", "raw"
meta = json.loads(
    dbutils.fs.head(f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/codebook_labels.json", 10_000_000)
)
b = spark.table(f"{CATALOG}.{SCHEMA}.bronze_fevs_2024")


def label_map(mapping):
    return F.create_map([F.lit(x) for kv in mapping.items() for x in kv])


def item(c):
    v = F.trim(F.col(c))
    return F.when(v.isNull() | v.isin("", "X"), None).otherwise(v.cast("int"))


cols = [
    F.col("RandomID").alias("respondent_id"),
    F.col("POSTWT").cast("double").alias("weight"),
    F.col("agency").alias("agency_code"),
    label_map(meta["agencies"])[F.col("agency")].alias("agency_name"),
    F.col("level1").alias("level1_code"),
    label_map(meta["level1"])[F.col("level1")].alias("level1_name"),
]
cols += [item(i).alias(i.lower()) for i in meta["likert_items"] + meta["multi_select_items"]]
cols.append(label_map(meta["labels"]["Q91"])[F.trim(F.col("Q91"))].alias("telework"))
cols += [
    label_map(meta["labels"][raw])[F.trim(F.col(raw))].alias(name)
    for raw, name in meta["demographics"].items()
]
leave = F.trim(F.col("DLEAVING"))
cols.append(label_map(meta["labels"]["DLEAVING"])[leave].alias("leaving_reason"))
answered = leave.isin("A", "B", "C", "D")
cols.append(F.when(answered, leave.isin("B", "C", "D").cast("int")).alias("any_intent_to_leave"))
cols.append(F.when(answered, (leave == "D").cast("int")).alias("leave_government"))
s = b.select(*cols)

for name, items in meta["constructs"].items():
    cs = [F.col(i.lower()) for i in items]
    answered_n = sum(F.when(c.isNotNull(), 1).otherwise(0) for c in cs)
    total = sum(F.coalesce(c, F.lit(0)) for c in cs)
    need = -(-len(items) // 2)  # at least half, rounded up (same as silver.py)
    score = F.when(answered_n >= need, total / answered_n)
    s = s.withColumn(f"{name}_score", score).withColumn(
        f"{name}_band",
        F.when(score < 3, "low").when(score < 4, "mid").when(score.isNotNull(), "high"),
    )

s.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.{SCHEMA}.silver_fevs_2024")

# Quality checks: fail loudly, like the local pipeline.
t = spark.table(f"{CATALOG}.{SCHEMA}.silver_fevs_2024")
assert t.count() == 674207
assert t.filter("weight IS NULL OR weight <= 0").count() == 0, "weights must be > 0"
assert t.select("respondent_id").distinct().count() == 674207, "duplicate respondent ids"
bad = [i for i in meta["likert_items"] if t.filter(f"{i.lower()} NOT BETWEEN 1 AND 5").count()]
assert not bad, f"values outside 1-5: {bad}"
print("silver ok")
