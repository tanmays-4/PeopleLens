# PeopleLens

HR teams run engagement surveys, then wait days for an analyst to answer simple questions.
General chatbots answer fast but invent numbers and can leak information about small groups.
PeopleLens answers in seconds from real survey data, shows where each number came from, and
refuses unsafe questions.

![demo](docs/demo.gif) <!-- placeholder: record the app and save as docs/demo.gif -->

**Main question:** when people have more autonomy and voice, and a supervisor who coaches them,
are they more engaged and less likely to want to leave, and does that hold in every group?
(The question was inspired by publicly described self-managed team models.)

> **Read before using the numbers.** This is **US federal** employee data (OPM FEVS 2024). It
> measures **stated intent** to leave, not actual exits. It shows **associations, not causes**.

## Architecture

```mermaid
flowchart LR
  subgraph Data["Phase 1: data pipeline (DuckDB + Parquet)"]
    RAW[FEVS 2024 CSV<br/>674,207 rows] --> B[Bronze<br/>raw as text]
    B --> S[Silver<br/>typed, labels, targets,<br/>autonomy/voice/coaching]
    S --> G[Gold<br/>aggregates only, n on every row,<br/>groups under 10 removed]
    S --> Q{{Quality checks<br/>fail loudly}}
  end
  subgraph Models["Phase 2: analysis"]
    S --> M[Logistic vs LightGBM<br/>SHAP, fairness]
    S --> O[Shared-ownership gaps<br/>bootstrap CIs]
    M --> G
    O --> G
  end
  subgraph Agent["Phase 3: agent (LangGraph)"]
    U([HR question]) --> C[classify] --> P{policy<br/>code rules + LLM}
    P -- unsafe --> R[polite refusal<br/>+ safe alternative]
    P -- safe --> PL[plan] --> T[tools]
    T --> D[draft] --> V{verify:<br/>every number in<br/>a tool result?}
    V -- no, once --> D
    V -- yes --> A[answer + n + chart<br/>+ limits + SQL trace]
    V -- still no --> F[show the table]
  end
  G --> T
  T --- TL[list_metrics · query_gold · compare_groups<br/>explain_drivers · make_chart]
  T --- PR[SQL guard · small-group hiding · differencing block]
  A --> APP[Streamlit app]
  R --> APP
  G --> DB[(Databricks Delta<br/>Phase 5)]
```

## Results

Every number below is generated from `reports/results.json` by `make docs`. None is typed by hand.

<!-- RESULTS:START -->
**Engagement index vs OPM's published 2024 figures** (weighted, all 674,207 respondents)

| | Ours | OPM | Difference |
|---|---|---|---|
| Engagement index | 72.97 | 73 | -0.03 |
| Leaders Lead | 62.70 | 63 | -0.30 |
| Supervisors | 81.29 | 81 | +0.29 |
| Intrinsic Work Exp. | 74.93 | 75 | -0.07 |

**Models on the held-out test set** (weighted; 95% bootstrap CIs)

| Target | Model | AUC | PR-AUC | Brier | Calibration error |
|---|---|---|---|---|---|
| Any intent to leave (37.0% base rate) | Logistic regression | 0.793 (0.790–0.796) | 0.713 (0.707–0.718) | 0.1722 (0.1709–0.1736) | 0.0098 (0.0078–0.0131) |
| Any intent to leave (37.0% base rate) | LightGBM | 0.805 (0.802–0.808) | 0.729 (0.724–0.735) | 0.1677 (0.1663–0.1691) | 0.0042 (0.0036–0.0076) |
| | LightGBM − logistic | 0.0122 (0.0112–0.0133) | | | |
| Leave for outside government (4.1% base rate) | Logistic regression | 0.809 (0.803–0.816) | 0.165 (0.154–0.176) | 0.0370 (0.0359–0.0382) | 0.0031 (0.0024–0.0046) |
| Leave for outside government (4.1% base rate) | LightGBM | 0.820 (0.813–0.826) | 0.180 (0.168–0.193) | 0.0366 (0.0355–0.0377) | 0.0019 (0.0015–0.0035) |
| | LightGBM − logistic | 0.0104 (0.0078–0.0128) | | | |

**Shared ownership: intent to leave, low vs high scorers** (percentage points; adjusted for agency, tenure, age group, supervisor status)

| Score | Cronbach's α | Outcome | n low / n high | Raw gap | Adjusted gap (95% CI) |
|---|---|---|---|---|---|
| Autonomy | 0.86 | any_intent_to_leave | 95,244 / 396,415 | 32.2 | 33.3 (32.8–33.7) |
| Autonomy | 0.86 | leave_government | 95,244 / 396,415 | 4.8 | 4.8 (4.5–5.0) |
| Voice | 0.82 | any_intent_to_leave | 147,873 / 279,511 | 40.0 | 40.6 (40.3–41.0) |
| Voice | 0.82 | leave_government | 147,873 / 279,511 | 6.3 | 6.2 (6.0–6.4) |
| Coaching | 0.91 | any_intent_to_leave | 63,892 / 451,005 | 39.9 | 39.6 (39.1–40.0) |
| Coaching | 0.91 | leave_government | 63,892 / 451,005 | 5.4 | 5.5 (5.2–5.7) |

Subgroup checks: in 28 of 30 groupings every level shows a gap whose CI is above zero. The gap *size* differs between levels in 26 of 30 groupings (Holm-corrected p < 0.05); with this many respondents even small differences are significant, so read the ranges in `reports/results.json`.

**Drivers (any intent to leave)**: LightGBM SHAP and logistic-regression contributions rank features similarly (Spearman ρ = 0.78; 10 of the top 10 shared; 0 flagged disagreements). Top 5 by SHAP: Q70, agency_code, Q46, Q72, Q71.

**Fairness (LightGBM, test set)**: largest minus smallest group AUC

| Variable | AUC gap (95% CI) | Lowest-AUC group |
|---|---|---|
| race | 0.015 (0.008–0.029) | Black or African American (AUC 0.796, n=16,020) |
| hispanic | 0.010 (0.002–0.022) | No (AUC 0.803, n=103,506) |
| disability | 0.019 (0.012–0.032) | No (AUC 0.799, n=98,264) |
| age_group | 0.042 (0.035–0.049) | 40 or Older (AUC 0.791, n=88,124) |
| supervisor_status | 0.020 (0.014–0.043) | Supervisor/Manager/Executive (AUC 0.789, n=26,596) |
| federal_tenure | 0.108 (0.100–0.118) | More than 20 years (AUC 0.725, n=30,143) |
| sex | 0.016 (0.008–0.025) | Male (AUC 0.799, n=53,641) |
| military_service | 0.039 (0.017–0.062) | Military Service (AUC 0.795, n=31,783) |

**Agent evaluation on the 60 frozen test questions**

_Not run yet: needs an LLM key (`make eval`). No agent numbers are claimed._

**Databricks vs local gold**: not checked yet (see databricks/README.md).
<!-- RESULTS:END -->

### What the results mean

- **Engagement index:** our replication of OPM's method matches the published 2024 scores to
  their published precision. That shows the weights and the "Do Not Know" handling are right.
- **LightGBM vs logistic regression:** LightGBM is better by a small, clearly non-zero margin.
  For an HR team the simpler logistic model is usually the better choice: it is nearly as
  accurate, already well calibrated, and its coefficients can be explained in one sentence.
  LightGBM is used here mainly as a check that no big non-linear effect was missed.
- **Drivers:** the top items are overall job, organisation and pay satisfaction and "I recommend
  my organization". These are close to the outcome itself. They tell you *where* things are
  wrong, not *what* to change. Agency and length of service also rank high, but the agent leaves
  them out of "drivers" because HR cannot act on them.
- **Shared ownership:** low scorers on autonomy, voice and coaching report far more intent to
  leave than high scorers. The gap barely moves after comparing like with like on agency,
  tenure, age and supervisor status, and it appears in every demographic group. This is still
  an association in one cross-sectional survey: people who are unhappy for other reasons may
  also rate their autonomy lower.
- **Fairness:** the model is noticeably less accurate for people with more than 20 years of
  service. A likely reason is that "leaving for another reason" includes planned retirement,
  which other survey answers do not predict well. We report this gap rather than tune it away.

## Privacy design

Enforced in code, not only in the prompt:

1. **Only aggregates reach the agent.** Its database holds only gold tables. DuckDB is opened
   in memory with external file access disabled and the configuration locked.
2. **SQL guard** (`agent/sql_guard.py`): parsed with sqlglot. It allows exactly one `SELECT` on
   gold tables, and rejects writes, commands, table functions such as `read_csv`, `UNION`
   and qualified names. A row limit is always added.
3. **Small groups:** any row with a count under 10 is hidden. Gold tables already drop such
   rows, and every tool result is filtered again.
4. **Metrics need counts:** a result that shows a percentage without its `n` is refused.
5. **Differencing block** (`agent/privacy.py`): the session remembers every group shown. If a
   parent's n minus the children shown leaves 1–9 people, the new row is hidden. The structure
   covered is agency inside government, segment inside agency, unit inside agency, and item
   inside agency. *Limit:* it does not cover every possible combination of filters.
6. **Refusals:** regex rules catch requests about individuals, protected characteristics used
   for decisions, prompt injection, SQL injection and tiny groups. An LLM classifier is a
   second layer. Each refusal is polite and offers a safe alternative.
7. **Data stays data:** tool results reach the LLM inside `<tool_results>` tags, with an
   instruction never to follow text found in them.
8. **Number verifier:** every number in an answer must match a tool result, allowing for
   rounding. If it doesn't, the answer is regenerated once, and after that the raw table is shown.
9. **No individual scoring:** the models are evaluated and explained at group level only. No
   row-level predictions are saved, and no feature scores or ranks a person.

## Limits

- US federal workforce only, one year (2024). It may not carry over to other employers.
- Stated intent, not real turnover. Associations, not causes.
- The public file collapses demographics (for example, 2 age groups) and blanks some answers to
  prevent re-identification, so missing demographics are not random.
- "Yes, other" probably includes planned retirement, so `any_intent_to_leave` mixes retirement
  with dissatisfaction. `leave_government` (D only) is the cleaner "leave to work elsewhere" target.
- Confidence intervals for the shared-ownership gaps treat respondents as independent. A
  cluster bootstrap by work unit is reported for the headline gaps and is wider.
- `compare_groups` CIs use the Kish effective sample size and treat the groups as independent.
- The agent evaluation needs a Gemini key. Until `make eval` has been run, no agent accuracy is
  claimed anywhere.
- Known limitation: the LLM safety classifier can refuse safe demographic questions. On the dev
  set it refused "What drives intent to leave among people aged 40 or older?" as a protected
  decision, while allowing a lookup for the same age group. The classifier prompt was left
  unchanged on purpose, so this counts as a false refusal in the results.

## Honest notes on method

- The test set for the models was scored once. Each use is logged in `reports/test_set_log.json`.
- The policy rules were drafted while the first evaluation questions were being written. The 12
  test refusal questions were then replaced with new ones written separately, and they were not
  run before the frozen test evaluation.
- After the first dev run, four plumbing fixes were made using the 20 dev questions only: plan
  steps with arguments outside `"args"` are accepted, `explain_drivers` accepts flat arguments,
  `compare_groups` rejects group fields it does not support instead of silently ignoring them,
  and a reply that is not valid JSON is retried once. A second dev round added three more: the
  answer prompt asks for item codes like (Q70), as the baseline's already did; the number check
  ignores the index scale ("out of 100"); and the agent re-plans once when every tool call returns
  no rows (never when rows were hidden for privacy). The text-to-SQL baseline was also given the
  same catalogue as the agent (segment values and agency codes), so the comparison is about
  tools and checks, not extra information.
- Before any agent run, driver ground truth was changed to survey items only, to match what the
  agent reports. This was a scoring fix, not tuning on results.
- Phase 6 (user pilot) was not run and is not reported.

## How to run

Requirements: Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo> && cd PeopleLens
make setup
cp .env.example .env          # optional: add an LLM for live answers
```

**Demo without data or an API key:** the Ask page has a demo mode with saved answers, clearly
labelled as saved.

```bash
make app
```

**Full pipeline:** download the 2024 FEVS Public Release Data File from
[OPM](https://www.opm.gov/fevs/public-data-file/) and place the CSV and codebook in `data/raw/`.

```bash
make pipeline    # Phase 1, about 1 minute
make phase2      # Phase 2: models + shared ownership + fairness (can take an hour; scores the test set)
make demo        # saved answers for demo mode
make docs        # regenerate the README results and docs/hr_brief.md
make app
```

**Agent evaluation** uses Google Gemini (`gemini-3.5-flash-lite`) by default. Put your key in
`.env` as `LLM_API_KEY` (see `.env.example`), and set `LLM_RPM` / `LLM_RPD` to the limits AI
Studio shows for your project.

```bash
make eval-dev    # 20 dev questions, 1 run
make eval        # 60 frozen test questions x 3 systems x 3 runs; writes reports/error_analysis.md
make docs
```

- **Free-tier safe:** a client-side limiter keeps under your requests-per-minute and
  requests-per-day limits. The daily count is saved to disk and resets at midnight Pacific time,
  like Google's quota. When the daily budget runs out, the run stops cleanly.
- **Resumable:** every answer is saved the moment it is scored
  (`reports/eval_runs/<split>_<system>.jsonl`). Re-running the same command skips what is done.
  Use `--fresh` to start over.
- **Cached:** responses are cached in `.cache/llm/`, keyed by model, prompt and run, so a resumed
  or repeated run never re-sends a request it has already paid for. The three runs use separate
  cache keys, so they are three real samples.
- **Costs** in the report are paid-tier equivalents. On the free tier nothing is billed, but
  Google may use free-tier prompts to improve its products. Here the prompts contain only
  aggregated public data.
- Gemini 3.5 Flash-Lite ignores `temperature`, so runs differ only through the model's own
  sampling.

**Databricks Free Edition:** see [databricks/README.md](databricks/README.md).

**Tests and lint** (CI runs these on synthetic data only, so no raw data is needed):

```bash
make test
make lint
```

## Project layout

```
src/peoplelens/        pipeline (bronze, silver, gold, quality, eei), models, ownership,
                       evaluation, agent/ (graph, tools, sql_guard, privacy, policy, verifier, llm)
app/                   Streamlit app (Overview, Ask PeopleLens, How reliable is this?)
eval/                  questions.jsonl, ground_truth_sql.json, hand_check.csv
databricks/            notebooks + upload guide
reports/               results.json (every reported number), error_analysis.md
docs/hr_brief.md       one-page summary for HR managers
tests/                 pytest on a synthetic fixture
```

## Data credit

U.S. Office of Personnel Management, *2024 Federal Employee Viewpoint Survey Public Release
Data File*, with its codebook and the Indices and Dimensions Guide. Engagement-index method and
published figures are from OPM's *2024 FEVS Technical Report* and *Governmentwide Management Report*.
The survey data is not included in this repository.
