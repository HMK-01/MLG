# MLGuard

**Offline-First Tabular ML & Data Drift Observability Platform**

MLGuard monitors tabular machine learning pipelines end-to-end on local hardware without external cloud dependencies.

## Core Capabilities
- **Authentication & RBAC:** JWT authentication with role-based permissions (`ADMIN`, `DATA_SCIENTIST`, `ML_ENGINEER`, `VIEWER`) and persistent audit logging.
- **Versioned Schema Registry & Idempotent Ingestion:** Enforces column names and logical types (`numeric`, `categorical`, `boolean`), computes SHA-256 content hashes to prevent duplicate storage, and generates statistical dataset profiles.
- **Deterministic Scenario Simulator:** Generates reproducible synthetic batches (`clean`, `covariate_shift`, `missingness_spike`, `label_drift`) seeded via NumPy.
- **Statistical Drift & Quality Engine:** Computes Population Stability Index (PSI), two-sample Kolmogorov-Smirnov (KS) statistics, base-2 Jensen-Shannon (JS) divergence, missingness deltas, and label shift.
- **Model Performance & Root-Cause Explainability:** Joins predictions with delayed ground truth to track Accuracy, Precision, Recall, F1, Brier Score, and Log Loss, ranking top drift contributors with actionable engineering recommendations.

## Quickstart (Windows PowerShell)

```powershell
# 1. Activate virtual environment and apply database migrations
.\venv\Scripts\Activate.ps1
alembic upgrade head

# 2. Start the FastAPI backend (Terminal 1)
uvicorn app.main:app --reload

# 3. Start the Streamlit observability console (Terminal 2)
streamlit run dashboard/app.py