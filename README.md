# MLGuard — Interactive ML Model Health & Diagnostic Advisor

MLGuard is a beginner-friendly machine learning diagnostic and governance platform. Upload a trained model (`.pkl` or `.joblib`), your baseline training dataset (`.csv`), and a new production dataset (`.csv`) to uncover why predictions fail, explore interactive **Bar, Pie/Donut, and Line drill-down charts**, inspect failing rows, and get tailored data and model-family upgrade recommendations.

---

## Key Features

* **Universal Model & Dataset Diagnostics:** Supports classification and regression models (Scikit-learn, XGBoost, LightGBM, etc.) alongside both **Labeled** (ground-truth accuracy / $R^2$ drop and exact failing rows) and **Unlabeled** (input shift, prediction drift, and low-confidence row flagging) datasets.
* **Interactive Visual Drill-Downs:**
  * **Overview & Health:** Before-vs.-now performance comparison bar chart and prediction split donut chart.
  * **Failure Breakdown:** Share-of-impact pie chart and feature severity ranking bar chart.
  * **Feature Drill-Down:** Side-by-side training vs. shifted distribution bar charts paired with bucket-by-bucket error-rate line trends.
  * **Failing Rows Explorer:** Row-level inspection highlighting missing values and incorrect or low-confidence predictions.
* **Actionable Fixes & Model Upgrade Advice:** Detects tree extrapolation limits, missing-value spikes, and linear-to-non-linear boundary shifts, generating concrete model-switch advice and downloadable CSV action plans.
* **Role-Based Admin Control Center:** Allows `ADMIN` users to quarantine and delete flagged models or datasets from both SQLite and disk, create workspace user accounts, and monitor audit activity.

---

## Project Structure

```text
MLGuard/
├── alembic/                  # Database migrations (uploaded_artifacts, users, audit_logs)
├── app/
│   ├── api/v1/               # FastAPI routers (auth, simple diagnostics, admin governance)
│   ├── core/                 # Security, JWT auth, audit logging, and settings
│   ├── db/                   # SQLAlchemy session and base setup
│   ├── models/               # ORM models (User, Workspace, AuditLog, UploadedArtifact)
│   └── services/             # Drift engine and beginner-friendly diagnostic advisor
├── dashboard/
│   └── app.py                # 6-tab interactive Plotly & Streamlit interface
├── scripts/
│   └── generate_demo_files.py # Generates sample .joblib model and baseline/shifted CSVs
├── tests/                    # Automated Pytest suite (Phases 0–6)
├── run_mlguard.ps1           # One-command Windows launcher for backend + frontend
├── PROGRESS.md               # Development milestones
└── GLOSSARY.md               # Plain-English ML monitoring & diagnostic glossary

```

---

## Quickstart Setup (Windows PowerShell)

1. **Create and activate a virtual environment:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

```


2. **Install dependencies:**
```powershell
pip install -e ".[dev]"

```


3. **Apply database migrations and seed initial users:**
```powershell
alembic upgrade head

```


*(If you need to create local test accounts, seed an `ADMIN` account such as `admin@mlguard.dev` and a `VIEWER` account such as `viewer@mlguard.dev` via the Admin Control Center or your seed command.)*
4. **Generate sample demo files (optional):**
```powershell
python scripts/generate_demo_files.py

```


This creates `churn_model.joblib`, `baseline.csv`, and `shifted_new.csv` inside `demo_samples/`.

---

## Running the Application

Start both the FastAPI backend (`http://127.0.0.1:8000`) and the Streamlit frontend (`http://localhost:8501`) with a single command:

```powershell
.\run_mlguard.ps1

```

Press `Ctrl + C` in the terminal to stop both servers cleanly.

*(If PowerShell blocks script execution in a fresh terminal, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.)*

---

## User & Admin Workflows

### Regular User Workflow (5 Steps)

1. **Sign In:** Enter your email and password in the left sidebar.
2. **Upload Artifacts:** Upload your `.pkl`/`.joblib` model, baseline training CSV, and new shifted CSV (target column is auto-detected if left blank).
3. **Diagnose:** Click **Diagnose Model & Visualize Shifts**.
4. **Explore Tabs 1–4:** Review overall accuracy/fit changes, inspect the failure share pie chart, drill down into individual feature distributions and error-rate line curves, and examine failing rows.
5. **Apply Fixes (Tab 5):** Review recommended model-family upgrades and download your CSV action plan.

### Admin Control Center Workflow (Tab 6 — `ADMIN` Only)

* **Artifact Quarantine & Cleanup:** View all uploaded models and CSVs with SHA-256 hashes and sizes, and delete problematic files from both SQLite and `data/artifacts/`.
* **User Management:** Create new `VIEWER` or `ADMIN` accounts within the workspace.
* **Audit Logs:** Monitor recent logins, diagnostic runs, user creations, and artifact deletions.

---

## Verification & Quality Checks

Run the full linting, strict type-checking, and test suites:

```powershell
ruff check .
mypy app
pytest -v

```

```

---
