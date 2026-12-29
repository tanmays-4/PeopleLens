.PHONY: setup pipeline phase2 demo estimate eval-dev eval app assets docs cv test lint

setup:
	uv sync

pipeline:      ## Phase 1: bronze -> silver -> gold + quality checks + EEI check
	uv run python -m peoplelens.pipeline

phase2:        ## Phase 2: models, shared-ownership analysis, fairness (touches the test set!)
	uv run python -m peoplelens.phase2

demo:          ## saved answers for the app's demo mode (no API key needed)
	uv run python scripts/make_demo_answers.py

estimate:      ## requests, time and cost for eval-dev and eval (sends nothing)
	uv run python scripts/estimate_eval.py

eval-dev:      ## Phase 4 on the 20 dev questions (needs an LLM in .env)
	uv run python -m peoplelens.evaluation --split dev --runs 1

eval:          ## Phase 4 on the 60 frozen test questions, 3 runs per system
	uv run python -m peoplelens.evaluation --split test --runs 3

app:
	uv run streamlit run app/streamlit_app.py

assets:        ## files to upload for the Databricks notebooks
	uv run python scripts/export_databricks_assets.py

docs:          ## README results table + docs/hr_brief.md from reports/results.json
	uv run python scripts/render_docs.py

cv:
	uv run python scripts/cv_numbers.py

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .
