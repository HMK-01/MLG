import hashlib
import io
from typing import Any

import pandas as pd

ALLOWED_LOGICAL_TYPES = {"numeric", "categorical", "boolean"}


class SchemaValidationError(Exception):
    """Structured schema or file validation error."""

    def __init__(self, code: str, message: str, errors: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.errors = errors or []


def compute_sha256(raw_bytes: bytes) -> str:
    """Return hex SHA-256 digest for raw file bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def parse_and_validate_csv(
    raw_bytes: bytes,
    filename: str,
    columns_spec: dict[str, str],
    required_extra_cols: list[str | None],
    max_bytes: int,
) -> pd.DataFrame:
    """Validate file type, size, encoding, columns, and column types, returning a DataFrame."""
    if not filename.lower().endswith(".csv"):
        raise SchemaValidationError(
            code="INVALID_FILE_TYPE",
            message="Only .csv files are accepted",
            errors=[{"filename": filename, "expected": ".csv"}],
        )

    if len(raw_bytes) == 0:
        raise SchemaValidationError(
            code="EMPTY_FILE",
            message="Uploaded CSV file is empty",
        )

    if len(raw_bytes) > max_bytes:
        raise SchemaValidationError(
            code="FILE_TOO_LARGE",
            message=f"File exceeds maximum allowed size of {max_bytes} bytes",
            errors=[{"size_bytes": len(raw_bytes), "max_bytes": max_bytes}],
        )

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except UnicodeDecodeError as exc:
        raise SchemaValidationError(
            code="INVALID_ENCODING",
            message="CSV file must be UTF-8 encoded",
            errors=[{"detail": str(exc)}],
        ) from exc
    except Exception as exc:
        raise SchemaValidationError(
            code="MALFORMED_CSV",
            message="Could not parse CSV file",
            errors=[{"detail": str(exc)}],
        ) from exc

    if df.empty:
        raise SchemaValidationError(
            code="EMPTY_DATASET",
            message="CSV contains headers but zero data rows",
        )

    expected_cols = set(columns_spec.keys()) | {c for c in required_extra_cols if c}
    actual_cols = set(df.columns)
    missing_cols = sorted(expected_cols - actual_cols)

    if missing_cols:
        raise SchemaValidationError(
            code="SCHEMA_MISMATCH",
            message="Uploaded CSV is missing required schema columns",
            errors=[{"missing_columns": missing_cols, "found_columns": list(df.columns)}],
        )

    type_errors: list[dict[str, Any]] = []
    for col_name, expected_type in columns_spec.items():
        series = df[col_name]
        non_null = series.dropna()
        if non_null.empty:
            continue

        if expected_type == "numeric":
            coerced = pd.to_numeric(non_null, errors="coerce")
            bad_count = int(coerced.isna().sum())
            if bad_count > 0:
                type_errors.append(
                    {
                        "column": col_name,
                        "expected_type": "numeric",
                        "invalid_row_count": bad_count,
                    }
                )
            else:
                df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
        elif expected_type == "boolean":
            allowed_bool = {True, False, 0, 1, "0", "1", "true", "false", "True", "False"}
            bad_mask = ~non_null.isin(allowed_bool)
            bad_count = int(bad_mask.sum())
            if bad_count > 0:
                type_errors.append(
                    {
                        "column": col_name,
                        "expected_type": "boolean",
                        "invalid_row_count": bad_count,
                    }
                )

    if type_errors:
        raise SchemaValidationError(
            code="COLUMN_TYPE_MISMATCH",
            message="One or more columns failed schema type validation",
            errors=type_errors,
        )

    return df


def build_dataset_profile(
    df: pd.DataFrame,
    columns_spec: dict[str, str],
    target_column: str | None = None,
) -> dict[str, Any]:
    """Compute summary statistics, missingness, distributions, and class balance."""
    row_count = int(len(df))
    column_count = int(len(df.columns))
    columns_profile: dict[str, Any] = {}

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / row_count) * 100.0, 4) if row_count > 0 else 0.0
        logical_type = columns_spec.get(col, str(series.dtype))

        col_info: dict[str, Any] = {
            "dtype": str(series.dtype),
            "logical_type": logical_type,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": int(series.nunique(dropna=True)),
        }

        is_bool = logical_type == "boolean" or pd.api.types.is_bool_dtype(series)
        if not is_bool and (logical_type == "numeric" or pd.api.types.is_numeric_dtype(series)):
            clean = pd.to_numeric(series, errors="coerce").dropna()
            if not clean.empty:
                col_info["stats"] = {
                    "min": float(clean.min()),
                    "q25": float(clean.quantile(0.25)),
                    "median": float(clean.median()),
                    "mean": float(clean.mean()),
                    "q75": float(clean.quantile(0.75)),
                    "max": float(clean.max()),
                    "std": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
                }
        else:
            top_counts = series.fillna("<MISSING>").astype(str).value_counts().head(10).to_dict()
            col_info["top_values"] = {str(k): int(v) for k, v in top_counts.items()}

        columns_profile[col] = col_info

    class_balance: dict[str, Any] | None = None
    if target_column and target_column in df.columns:
        counts = df[target_column].dropna().astype(str).value_counts().to_dict()
        total_labeled = sum(counts.values())
        class_balance = {
            "target_column": target_column,
            "counts": {str(k): int(v) for k, v in counts.items()},
            "proportions": {
                str(k): round(int(v) / total_labeled, 6) for k, v in counts.items()
            }
            if total_labeled > 0
            else {},
        }

    return {
        "row_count": row_count,
        "column_count": column_count,
        "columns": columns_profile,
        "class_balance": class_balance,
    }
