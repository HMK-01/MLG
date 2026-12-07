# MLGuard — Requirements Traceability Matrix

| Feature / Requirement | Phase | Verification Method |
| :--- | :--- | :--- |
| Repository, venv, Constitution, CI pipeline (ruff, mypy, pytest) | Phase 0 | `pytest`, `ruff check .`, `mypy app`, GitHub Actions green |
| Config (.env), SQLite/SQLAlchemy, Alembic, JSON logging, JWT auth, RBAC, audit log | Phase 1 | Auth/RBAC pytest suite, Alembic migration test, Streamlit `/health` check |
| Schema registry, idempotent dataset ingestion, file/schema validation, profiling | Phase 2 | Upload validation & profiling pytest suite |
| Deterministic synthetic generators (churn & fraud) and data corruption injectors | Phase 3 | Seed determinism & injector tolerance pytest suite + CLI run |
| Model training, SHA-256 artifact signing, ADMIN-only registry, tamper-safe loader | Phase 4 | Tamper rejection, RBAC, and prediction pytest suite |
| Frozen baseline binning, stats, baseline predictions, feature importance | Phase 5 | Bin reproducibility & baseline API pytest suite |
| Data quality checks (missing, invalid, duplicates, unseen categories, outliers) | Phase 6 | Quality scoring & injection detection pytest suite |
| Drift detection (PSI, KS, Wasserstein, chi-square, prediction & label drift) | Phase 7 | Exact math unit tests & sample-size guard pytest suite |
| Ground-truth joins (late/duplicate/orphan), performance metrics, confidence bands | Phase 8 | Scikit-learn parity & edge-case label pytest suite |
| SHAP local/global explanations, segment error analysis, evidence-only RCA | Phase 9 | SHAP retrieval, RCA ranking, and caveat presence pytest suite |
| Normalized Health Score (provisional support), alert deduplication, recommendations | Phase 10 | End-to-end health, cooldown, and recommendation pytest suite |
| Deterministic facts, template NLG, numeric/causal verifier, remediation playbook | Phase 11 | Role personalization, verifier safety, and feedback ranking pytest suite |
| Interactive Streamlit dashboard across all monitoring, RCA, alert & insight views | Phase 12 | API client unit tests & headless page smoke test |
| APScheduler recurring jobs, lock concurrency guard, Python SDK, ingestion CLI | Phase 13 | Scheduler concurrency/failure & SDK round-trip pytest suite |
| 500k-row performance benchmark, security audit, Docker Compose, GitHub Pages docs | Phase 14 | Full E2E demo, security suite, benchmark assertions, offline smoke test |