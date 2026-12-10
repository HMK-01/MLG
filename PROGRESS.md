# MLGuard Build Progress

- **Current Phase:** COMPLETE (Phases 0–5 finished)
- **OS:** Windows | **Python:** 3.10.11 | **Git:** 2.47.1

## Phase 0 Completion Report
- **Status:** PASS
- **Evidence:** Local `ruff check .`, `mypy app`, `pytest -v` green; pushed `Phase 0: Constitution, tools, and repository complete` to `https://github.com/HMK-01/MLG.git` with green GitHub Actions CI.

## Phase 1 Completion Report
- **Status:** PASS
- **Evidence:** Alembic migration `1d9506c2f426` applied on empty & dev SQLite DBs; `6 passed in 4.62s` (`ruff` and `mypy` clean); live `uvicorn` + `streamlit` verified `/health`, JWT login, `ADMIN` access, and `VIEWER` 403 block.

## Phase 2 Completion Report
- **Status:** PASS
- **Evidence:** Alembic migration `f931062881b4` (`schemas`, `datasets`) applied; `8 passed` in `pytest -v` (`ruff` and `mypy` clean); verified schema validation, statistical profiling, and SHA-256 idempotent deduplication.

## Phase 3 Completion Report
- **Status:** PASS
- **Evidence:** Implemented `app/services/simulator.py` and `POST /api/v1/datasets/simulate`; fixed boolean quantile handling in `app/services/ingestion.py`; `10 passed` in `pytest -v` (`ruff` and `mypy` clean).

## Phase 4 Completion Report
- **Status:** PASS
- **Evidence:** Applied `add_monitoring_runs` migration; implemented `app/services/drift.py` (PSI, KS, JS Divergence, missingness delta, target drift) and `/api/v1/monitoring/runs`; `12 passed` in `pytest -v` (`ruff` and `mypy` clean).

## Phase 5 Completion Report
- **Status:** PASS
- **Evidence:** Implemented `app/services/performance.py` (NumPy classification metrics, ground-truth joins, root-cause explainability), extended `/api/v1/monitoring/runs`, built the 4-tab `dashboard/app.py`, and passed all `13` tests (`ruff` and `mypy` clean).
## Phase 6 — Interactive Diagnostic Advisor, Visual Drill-Downs & Admin Governance (Completed)
* **Beginner-Friendly 5-Step Diagnostic Engine (`app/services/simple_advisor.py`, `app/api/v1/simple.py`):**
  * Supports universal `.pkl` / `.joblib` model uploads (classification and regression) across all authenticated users.
  * Automatically detects **Labeled Mode** (ground-truth accuracy / $R^2$ drop and exact failing rows) vs. **Unlabeled Mode** (input shifts, prediction drift, and low-confidence row flagging).
  * Correlates prediction failures directly with shifted features and recommends tailored model-family upgrades (e.g., Linear to Tree ensembles, tree extrapolation limits, missing-value pipelines).
* **Interactive 6-Tab Plotly Dashboard (`dashboard/app.py`):**
  * Replaced technical schema views with a streamlined 6-tab interface featuring interactive **Bar, Pie/Donut, and Line drill-down charts**, a **Failing Rows Explorer**, and downloadable CSV remediation plans.
  * Removed pre-filled login credentials so sign-in fields start blank on every session.
* **Admin Control Center & Artifact Persistence (`app/models/artifacts.py`, `app/api/v1/admin.py`):**
  * Added the `uploaded_artifacts` table via Alembic migration (`e52c4058109a`) to track uploaded models and CSVs with SHA-256 hashes and file sizes.
  * Added `ADMIN`-only endpoints and UI controls to quarantine/delete flagged models and datasets from both SQLite and disk, create workspace users, and inspect recent audit logs.
* **Developer Tooling & Demo Assets (`scripts/generate_demo_files.py`, `run_mlguard.ps1`):**
  * Added a single-command PowerShell launcher (`run_mlguard.ps1`) to run Alembic migrations, FastAPI, and Streamlit together, plus a demo generator script for local testing.