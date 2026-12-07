# MLGuard — Project Constitution (Locked Decisions)

## Product & Scope
- **Product:** MLGuard. Product-grade, built with zero cost. Self-hosted (Docker Compose), fully offline after setup.
- **Scope:** Generic architecture (schema registry, workspaces, multiple models). Classification only (binary and multiclass), with a clean extension point for regression later. Proven with two demos: customer churn and credit-card fraud (class imbalance), so nothing is secretly churn-only.
- **Out of scope:** LLM training or inference, GPU or deep learning, Kubernetes, distributed computing, large-scale streaming, automatic deployment, automatic model replacement, automatic business decisions. Retraining is only ever a recommendation.

## Locked Tech Stack
- **Language & Data:** Python 3.10+, Pandas, NumPy, SciPy, scikit-learn, XGBoost, SHAP
- **Backend & Storage:** FastAPI, SQLAlchemy + Alembic, SQLite default (Postgres supported without app-logic change), APScheduler
- **Dashboard & Tracking:** Streamlit + Plotly, MLflow (optional local tracking)
- **Quality, CI & Packaging:** pytest, ruff, mypy, pre-commit, GitHub Actions, Docker Compose (Docker introduced in Phase 14)
- **Drift Math:** Custom statistical code for drift (single source of truth per metric); add Evidently only if explicitly requested.

## Hardware & Runtime Targets
- CPU only, 8 GB RAM, works with 50,000 to 500,000 rows, no internet after install.
- 500k-row monitoring run in under 5 minutes and under 6 GB RAM.
- Read-API p95 latency under 300 ms; cold start under 30 seconds.

## Cross-Cutting Rules
1. **Canonical Severity Scale:** `NONE` / `LOW` / `MEDIUM` / `HIGH` everywhere. Every metric (PSI, KS, Wasserstein, chi-square, etc.) maps to it through one config table.
2. **Effect Size Over P-Values:** With large data, p-values flag everything. Use effect-size thresholds, enforce minimum sample sizes, and report `INSUFFICIENT_DATA` instead of guessing.
3. **Frozen Binning:** Bins are computed once at baseline time (baseline quantiles, explicit empty-bin smoothing, an `"unseen category"` bucket) and reused for every later comparison. PSI bands default: `< 0.10` LOW, `0.10–0.25` MEDIUM, `> 0.25` HIGH (configurable).
4. **Four Drift Types:** Covariate drift, prediction/score drift, label drift, and the performance gap. Without labels, concept drift is reported only as `"suspected"`, never `"confirmed"`.
5. **Health Score:** Normalize each dimension to 0–100, weighted sum (defaults: quality 0.20, drift 0.20, performance 0.30, uncertainty 0.15, error 0.15, all configurable). If a dimension is unavailable (usually performance before labels arrive), renormalize weights and mark the score provisional. Bands: `90–100 HEALTHY`, `75–89 STABLE`, `50–74 WARNING`, `0–49 CRITICAL`.
6. **Confidence Bands:** Probability `>= 0.80` High, `0.60–0.79` Medium, `< 0.60` Low (configurable).
7. **Recommendation States:** `NO_ACTION`, `MONITOR`, `INVESTIGATE`, `RETRAIN_RECOMMENDED`, each with evidence level `LOW` / `MEDIUM` / `HIGH` and the specific numbers behind it.
8. **Alert Lifecycle & Deduplication:** Alerts have a dedup key, cooldown, and `open` / `acknowledged` / `resolved` / `reopened` states so the scheduler never spams.
9. **Ground Truth Joins:** Join on `prediction_id`, with explicit handling for late, duplicate, and orphan labels, and a minimum label count before metrics are trusted.
10. **Security:** Hashed passwords (bcrypt/argon2), JWT auth, role-based access (`ADMIN`, `DATA_SCIENTIST`, `ML_ENGINEER`, `VIEWER`), validated uploads (type, size, schema), no secrets in logs or Git (use `.env`), audit log of sensitive actions. Model artifacts are loaded only if registered by an `ADMIN` and the SHA-256 hash matches.
11. **Evidence vs. Causation:** All root-cause output is labeled `"detected evidence"` or `"possible cause"`, never proven cause, and always cites numbers.
12. **Structured Logging:** JSON lines from Phase 1 onward.
13. **Tests in Every Phase:** CI must be green before a phase counts as done.

## The Insight Engine Contract (Facts, Narration, Verifier)
1. **Facts Layer (Deterministic):** Engines emit structured findings (`{type, feature, metric, value, severity, first_seen_run, consecutive_runs, trend}`). No generated text here.
2. **Narration Layer:** Template-based NLG with a variation engine behind `narrate(facts, profile) -> text`. No LLM in v1.
3. **Verifier Layer:** Checks that every number and feature name in the text exists in the facts, and that no causal claim goes beyond `"possible cause"`. Falls back to a safe template on failure.
4. **Personalization Profile:** Uses role (`VIEWER`, `DATA_SCIENTIST`, `ML_ENGINEER`), model business context, finding history, user preferences, and specific evidence.
5. **Remediation Playbook:** Versioned YAML/JSON library of generic fixes with preconditions, steps, expected effect, effort, and risk; ranked against actual evidence, parameterized, and updated by user feedback. Advisory only.

## Core Data Model & API
- **Entities:** `workspaces`, `users`, `schemas`, `datasets`, `production_batches`, `models`, `model_versions`, `baselines`, `predictions`, `ground_truth`, `monitoring_runs`, `data_quality_results`, `drift_results`, `performance_results`, `uncertainty_results`, `error_analysis`, `explanations`, `root_cause_results`, `health_scores`, `alerts`, `retraining_recommendations`, `insights`, `playbook_feedback`, `monitoring_configuration`, `scheduler_jobs`, `audit_log`.
- **API Prefix:** `/api/v1`