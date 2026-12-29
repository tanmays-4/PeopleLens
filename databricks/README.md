# Running the pipeline on Databricks Free Edition

These notebooks run the same bronze → silver → gold steps as the local pipeline, writing
Delta tables in Unity Catalog. Notebooks in Free Edition have restricted internet access, so
the data is uploaded by hand and nothing is downloaded from inside a notebook.

> Status: the notebooks are written to mirror the local code, but they have **not** been run
> by the author yet. Step 6 is how you confirm they match. Until `databricks_check.all_match`
> is `true` in `reports/results.json`, do not claim the Databricks numbers match.

## 1. Prepare the two small asset files locally

```bash
uv run python scripts/export_databricks_assets.py
```

This writes `databricks/assets/codebook_labels.json` (code → label maps from the public codebook)
and `databricks/assets/gold_queries.json` (the gold SQL from `src/peoplelens/gold.py`,
transpiled from DuckDB to Databricks SQL with sqlglot).

## 2. Create the schema and volume

1. Sign in to Databricks Free Edition and open **Catalog** in the left sidebar.
2. Open the `workspace` catalog → **Create schema** → name it `peoplelens`.
3. Open `peoplelens` → **Create** → **Volume** → name `raw`, type *Managed*.

(If your catalog is not called `workspace`, change `CATALOG` at the top of each notebook.)

## 3. Upload the files to the volume

Open the volume `workspace.peoplelens.raw` → **Upload to this volume**, and upload:

- `data/raw/2024_OPM_FEVS_PRDF_rv20261007.csv` (about 146 MB)
- `databricks/assets/codebook_labels.json`
- `databricks/assets/gold_queries.json`

## 4. Import the notebooks

**Workspace** → your user folder → **Import** → choose the four files `01_bronze.py`,
`02_silver.py`, `03_gold.py`, `04_export_check.py` from this folder. (Or connect the repo as a
Git folder.) Attach each to **Serverless** compute.

## 5. Run them in order

1. `01_bronze`: reads the CSV with every column as text and writes `bronze_fevs_2024`. Asserts
   674,207 rows and 96 columns.
2. `02_silver`: types columns, treats blank and `X` as missing, adds labels, targets and the
   Autonomy, Voice and Coaching scores, and writes `silver_fevs_2024`. Asserts the row count,
   weights above zero, unique IDs and the 1–5 range.
3. `03_gold`: runs the gold SQL and applies the same rule that hides groups under 10
   respondents, writing `gold_*` Delta tables.
4. `04_export_check`: writes each gold table as CSV to `/Volumes/workspace/peoplelens/raw/export/`.

## 6. Check that Databricks matches the local numbers

Download the `export` folder from the volume (Catalog Explorer → volume → folder → **Download**)
into `data/databricks_export/`, then run:

```bash
uv run python scripts/compare_databricks.py data/databricks_export
```

For each table, this reports the row counts and the largest absolute difference in every
numeric column, and writes `databricks_check` into `reports/results.json`. A match means the same
rows and a difference below 1e-6. Small floating-point differences are expected. Larger ones mean a
step differs, so find the cause before reporting the result.

Not mirrored on Databricks: `item_dictionary` (codebook metadata), `model_drivers` and
`ownership_gaps` (Phase 2 outputs). The comparison covers the six aggregate tables.
