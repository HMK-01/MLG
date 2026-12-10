# MLGuard Glossary

- **Commit (Git):** A saved snapshot of your project files at a specific point in time, labeled with a short message describing what changed.
- **Continuous Integration (CI):** An automated check (run via GitHub Actions) that tests and lints your code every time you push changes.
- **Linter (`ruff`):** A tool that automatically scans your code for formatting issues, unused imports, and common mistakes.
- **Type Checker (`mypy`):** A tool that verifies variables and functions use consistent data types (like text vs. numbers) before running the program.
- **Virtual Environment (`venv`):** An isolated folder holding Python and project-specific libraries so they do not conflict with other projects on your computer.
- **API (Application Programming Interface):** A structured set of web URLs (endpoints) that lets a dashboard or script send and receive data from the backend server.
- **Migration (`Alembic`):** A version-controlled script that creates or updates database tables safely without losing existing data.
- **JWT (JSON Web Token):** A digitally signed login token issued after verifying your password, sent with future requests to prove your identity and role.
- **RBAC (Role-Based Access Control):** Restricting what actions a user can perform based on their assigned role (`ADMIN`, `DATA_SCIENTIST`, `ML_ENGINEER`, or `VIEWER`).
- **Schema Registry:** A central catalog storing the expected column names, data types (`numeric`, `categorical`, `boolean`), ID columns, and target class for each dataset.
- **Idempotent Ingestion:** Uploading the exact same file more than once safely returns the existing record without creating duplicate data.
- **SHA-256 Hash:** A unique 64-character digital fingerprint computed from a file's bytes; even a single changed character produces a completely different hash.
- **Data Profile:** An automatic statistical summary of an uploaded dataset (row count, column count, missing value percentages, data types, numeric/categorical distributions, and target class balance).
- **Covariate Shift:** A change in the statistical distribution of input features between baseline training data and live production data (e.g., customer tenure or transaction amounts shifting higher or lower).
- **Deterministic Seed (`random_seed`):** A fixed starting integer passed to a random number generator so synthetic data and drift scenarios produce the exact same rows every time they run.
- **Population Stability Index (PSI):** A symmetric metric measuring how much a feature's distribution has shifted between a baseline dataset and a current batch (`PSI < 0.10` = stable, `0.10–0.25` = moderate shift, `>= 0.25` = significant drift).
- **Kolmogorov-Smirnov (KS) Statistic:** The maximum vertical distance between the cumulative distribution functions (CDFs) of two numeric samples (`0.0` = identical, `1.0` = completely disjoint).
- **Jensen-Shannon (JS) Divergence:** A bounded (`0.0` to `1.0`), symmetric distance between two categorical probability distributions that handles zero-count categories safely without dividing by zero.
- **Monitoring Run (`monitoring_runs`):** A persisted comparison between a `baseline` (reference) dataset and a `current` (production) dataset that records per-feature drift metrics, data quality deltas, overall severity (`OK`, `WARN`, `CRITICAL`), and human-readable explanations.
## Diagnostic & Governance Terms
* **Labeled Mode:** Diagnostic mode triggered when the new/shifted CSV contains the ground-truth target column (e.g., `churn`, `price`), allowing MLGuard to measure exact accuracy or $R^2$ drops and highlight wrong predictions.
* **Unlabeled Mode:** Diagnostic mode triggered when the new/shifted CSV contains only input features without ground-truth answers, focusing on distribution shifts, prediction drift, and low-confidence rows.
* **Tree Extrapolation Limit:** A known limitation of tree-based models (`RandomForest`, `DecisionTree`, `GradientBoosting`) where predictions flatten out and cannot exceed the minimum or maximum target values seen during training.
* **Artifact Quarantine / Deletion:** Admin governance action that removes untrusted, corrupted, or obsolete `.pkl`/`.joblib` models and CSV files from both the database (`uploaded_artifacts`) and local storage (`data/artifacts/`).
* **Drill-Down Chart:** Interactive visualization allowing users to move from a macro performance summary (Before vs. Now bar/donut charts) down into feature-level value distributions and bucket-by-bucket error-rate line trends.