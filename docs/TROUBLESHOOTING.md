# MLGuard Troubleshooting Log

| Phase | Symptom | Cause | Fix |
| :--- | :--- | :--- | :--- |
| 0 | `ruff` reported `W292 No newline at end of file` in `tests/test_smoke.py` | File saved without a trailing blank line | Ran `ruff check . --fix` to append trailing newline |