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