# MLGuard Troubleshooting Log

| Phase | Symptom | Cause | Fix |
| :--- | :--- | :--- | :--- |
| 0 | `ruff` reported `W292 No newline at end of file` in `tests/test_smoke.py` | File saved without a trailing blank line | Ran `ruff check . --fix` to append trailing newline |
| 0 | `git push` failed with `Password authentication is not supported` | GitHub requires browser OAuth or a Personal Access Token instead of account passwords | Configured `git config --global credential.helper manager` and signed in via browser |
| 1 | `test_alembic_migration_on_empty_db` saw empty table set | `alembic/env.py` unconditionally overwrote `sqlalchemy.url` with `settings.database_url` | Only set `settings.database_url` when `sqlalchemy.url` is unset or default placeholder |
| 1 | Login returned `422 Unprocessable Entity` for `@test.local` emails | Pydantic `EmailStr` rejects reserved `.local` TLD | Replaced `.local` test and default addresses with `@example.com` |
| 3 | `build_dataset_profile` raised `TypeError: numpy boolean subtract` on simulated data | `pd.api.types.is_numeric_dtype` evaluates to `True` for `bool` columns, causing `quantile()` to fail | Excluded `bool` dtypes and `logical_type == "boolean"` from numeric quantile calculations |