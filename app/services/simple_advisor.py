import io
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from app.services.drift import evaluate_drift_and_quality


def infer_columns_spec(
    df: pd.DataFrame,
    exclude_cols: set[str],
) -> dict[str, str]:
    """Infer logical column types ('numeric', 'categorical', 'boolean') automatically."""
    spec: dict[str, str] = {}
    for col in df.columns:
        if col in exclude_cols:
            continue
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            spec[col] = "boolean"
        elif pd.api.types.is_numeric_dtype(series):
            spec[col] = "numeric"
        else:
            spec[col] = "categorical"
    return spec


def _detect_target_column(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    explicit_target: str | None = None,
) -> str | None:
    """Resolve the target/label column either explicitly or by common naming conventions."""
    common_cols = set(baseline_df.columns) & set(current_df.columns)
    if explicit_target and explicit_target.strip():
        col = explicit_target.strip()
        if col in common_cols:
            return col
        raise ValueError(f"Target column '{col}' was not found in both CSV files.")

    candidates = ["target", "label", "y", "churn", "default", "is_fraud", "outcome", "class"]
    lower_map: dict[str, str] = {str(c).lower(): str(c) for c in common_cols}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _detect_prediction_column(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    target_column: str | None,
) -> str | None:
    """Detect an existing prediction column when no serialized model file is uploaded."""
    common_cols = set(baseline_df.columns) & set(current_df.columns)
    candidates = ["prediction", "pred", "y_pred", "pred_prob", "probability", "score", "predicted"]
    lower_map: dict[str, str] = {
        str(c).lower(): str(c) for c in common_cols if c != target_column
    }
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _score_series_pair(
    y_true_base: pd.Series,
    y_pred_base: NDArray[Any],
    y_true_curr: pd.Series,
    y_pred_curr: NDArray[Any],
) -> dict[str, Any]:
    """Compute beginner-friendly Accuracy % (classification) or R2 Fit % (regression)."""
    is_numeric_target = pd.api.types.is_numeric_dtype(y_true_base)
    unique_vals = y_true_base.dropna().unique()
    is_classification = (not is_numeric_target) or (len(unique_vals) <= 15)

    if is_classification:
        if np.issubdtype(y_pred_base.dtype, np.floating) and len(unique_vals) == 2:
            sorted_classes = sorted(unique_vals, key=lambda v: str(v))
            pos_class = sorted_classes[-1]
            y_b_bin = np.array([1 if v == pos_class else 0 for v in y_true_base])
            y_c_bin = np.array([1 if v == pos_class else 0 for v in y_true_curr])
            p_b = (y_pred_base >= 0.5).astype(int)
            p_c = (y_pred_curr >= 0.5).astype(int)
            base_acc = float(np.mean(p_b == y_b_bin) * 100.0)
            curr_acc = float(np.mean(p_c == y_c_bin) * 100.0)
        else:
            b_true_str = y_true_base.astype(str).to_numpy()
            c_true_str = y_true_curr.astype(str).to_numpy()
            b_pred_str = pd.Series(y_pred_base).astype(str).to_numpy()
            c_pred_str = pd.Series(y_pred_curr).astype(str).to_numpy()
            base_acc = float(np.mean(b_pred_str == b_true_str) * 100.0)
            curr_acc = float(np.mean(c_pred_str == c_true_str) * 100.0)

        delta = round(curr_acc - base_acc, 2)
        return {
            "task_type": "classification",
            "metric_name": "Accuracy",
            "baseline_score_pct": round(base_acc, 2),
            "current_score_pct": round(curr_acc, 2),
            "delta_pct": delta,
            "dropped": delta <= -3.0,
        }

    yb = pd.to_numeric(y_true_base, errors="coerce").to_numpy(dtype="float64")
    yc = pd.to_numeric(y_true_curr, errors="coerce").to_numpy(dtype="float64")
    pb = y_pred_base.astype("float64")
    pc = y_pred_curr.astype("float64")

    def _r2_pct(y: NDArray[Any], p: NDArray[Any]) -> float:
        ss_res = float(np.sum((y - p) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot <= 1e-12:
            return 100.0 if ss_res <= 1e-12 else 0.0
        r2 = 1.0 - (ss_res / ss_tot)
        return round(float(np.clip(r2 * 100.0, 0.0, 100.0)), 2)

    base_fit = _r2_pct(yb, pb)
    curr_fit = _r2_pct(yc, pc)
    delta = round(curr_fit - base_fit, 2)
    return {
        "task_type": "regression",
        "metric_name": "Prediction Fit (R²)",
        "baseline_score_pct": base_fit,
        "current_score_pct": curr_fit,
        "delta_pct": delta,
        "dropped": delta <= -5.0,
    }


def _run_uploaded_model(
    model_bytes: bytes,
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Load any joblib/pickle ML model and run predictions on baseline and current features."""
    try:
        model = joblib.load(io.BytesIO(model_bytes))
    except Exception as exc:
        raise ValueError(f"Could not load uploaded model file: {exc}") from exc

    if not hasattr(model, "predict"):
        raise ValueError("Uploaded model does not have a .predict() method.")

    expected_features = list(getattr(model, "feature_names_in_", feature_cols))
    missing_base = [c for c in expected_features if c not in baseline_df.columns]
    missing_curr = [c for c in expected_features if c not in current_df.columns]
    if missing_base or missing_curr:
        raise ValueError(
            f"CSV files are missing model input columns: {sorted(set(missing_base + missing_curr))}"
        )

    X_base = baseline_df[expected_features]
    X_curr = current_df[expected_features]

    try:
        pred_base = np.asarray(model.predict(X_base))
        pred_curr = np.asarray(model.predict(X_curr))
    except Exception as exc:
        raise ValueError(f"Model prediction failed on uploaded CSVs: {exc}") from exc

    return pred_base, pred_curr


def _build_visual_distributions(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns_spec: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Build lightweight chart-ready distributions for each feature column."""
    visuals: dict[str, dict[str, Any]] = {}
    for col, logical_type in columns_spec.items():
        b_miss = round(float(baseline_df[col].isna().mean() * 100.0), 2)
        c_miss = round(float(current_df[col].isna().mean() * 100.0), 2)

        if logical_type == "numeric":
            b_clean = pd.to_numeric(baseline_df[col], errors="coerce").dropna().to_numpy()
            c_clean = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy()
            combined = (
           np.concatenate([b_clean, c_clean])
           if (len(b_clean) + len(c_clean))
           else np.array([0.0, 1.0])
       )
            lo, hi = float(np.min(combined)), float(np.max(combined))
            if hi <= lo:
                hi = lo + 1.0
            edges = np.linspace(lo, hi, 9)
            b_counts, _ = np.histogram(b_clean, bins=edges)
            c_counts, _ = np.histogram(c_clean, bins=edges)
            labels = [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(len(edges) - 1)]
            b_pct = [round(float(x / max(1, len(b_clean)) * 100.0), 2) for x in b_counts]
            c_pct = [round(float(x / max(1, len(c_clean)) * 100.0), 2) for x in c_counts]
            visuals[col] = {
                "type": "numeric",
                "labels": labels,
                "baseline_pct": b_pct,
                "current_pct": c_pct,
                "baseline_missing_pct": b_miss,
                "current_missing_pct": c_miss,
                "baseline_avg": round(float(np.mean(b_clean)), 2) if len(b_clean) else 0.0,
                "current_avg": round(float(np.mean(c_clean)), 2) if len(c_clean) else 0.0,
            }
        else:
            b_str = baseline_df[col].dropna().astype(str)
            c_str = current_df[col].dropna().astype(str)
            top_cats = list(
                pd.concat([b_str, c_str]).value_counts().head(8).index
            )
            b_vc = b_str.value_counts(normalize=True) * 100.0
            c_vc = c_str.value_counts(normalize=True) * 100.0
            visuals[col] = {
                "type": "categorical",
                "labels": top_cats,
                "baseline_pct": [round(float(b_vc.get(cat, 0.0)), 2) for cat in top_cats],
                "current_pct": [round(float(c_vc.get(cat, 0.0)), 2) for cat in top_cats],
                "baseline_missing_pct": b_miss,
                "current_missing_pct": c_miss,
            }
    return visuals


def run_simple_analysis(
    baseline_bytes: bytes,
    current_bytes: bytes,
    model_bytes: bytes | None = None,
    target_column: str | None = None,
) -> dict[str, Any]:
    """Execute beginner-friendly end-to-end drift, accuracy, and improvement advisor."""
    try:
        baseline_df = pd.read_csv(io.BytesIO(baseline_bytes))
        current_df = pd.read_csv(io.BytesIO(current_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read CSV file: {exc}") from exc

    if baseline_df.empty or current_df.empty:
        raise ValueError("Both baseline and new CSV files must contain at least one data row.")

    resolved_target = _detect_target_column(baseline_df, current_df, target_column)
    existing_pred_col = (
        None
        if model_bytes is not None
        else _detect_prediction_column(baseline_df, current_df, resolved_target)
    )

    exclude_cols = {c for c in [resolved_target, existing_pred_col] if c}
    for col in baseline_df.columns:
        if col.lower() in {"id", "row_id", "tx_id", "customer_id", "pred_id"}:
            exclude_cols.add(col)

    columns_spec = infer_columns_spec(baseline_df, exclude_cols=exclude_cols)
    if not columns_spec:
        raise ValueError("No feature columns found to compare between the two CSV files.")

    feature_cols = list(columns_spec.keys())
    drift_results = evaluate_drift_and_quality(
        baseline_df=baseline_df,
        current_df=current_df,
        columns_spec=columns_spec,
        target_column=resolved_target,
    )

    performance_summary: dict[str, Any] | None = None
    if resolved_target is not None:
        if model_bytes is not None:
            pred_base, pred_curr = _run_uploaded_model(
                model_bytes=model_bytes,
                baseline_df=baseline_df,
                current_df=current_df,
                feature_cols=feature_cols,
            )
            performance_summary = _score_series_pair(
                baseline_df[resolved_target],
                pred_base,
                current_df[resolved_target],
                pred_curr,
            )
        elif existing_pred_col is not None:
            pred_base = baseline_df[existing_pred_col].to_numpy()
            pred_curr = current_df[existing_pred_col].to_numpy()
            performance_summary = _score_series_pair(
                baseline_df[resolved_target],
                pred_base,
                current_df[resolved_target],
                pred_curr,
            )

    plain_factors: list[dict[str, Any]] = []
    suggestions: list[str] = []

    for col_name, info in drift_results.get("features", {}).items():
        if info.get("status") == "OK":
            continue

        miss_delta = float(info.get("missing_delta_pct", 0.0))
        if info.get("quality_status") != "OK":
            reason = (
                f"'{col_name}' now has {info['current_missing_pct']:.1f}% missing values "
                f"(up from {info['baseline_missing_pct']:.1f}%)."
            )
            impact = round(miss_delta / 15.0, 3)
            suggestions.append(
                f"Fix missing data in '{col_name}' before feeding it to your model "
                "(fill missing values or check your data collection step)."
            )
        elif info.get("logical_type") == "numeric":
            b_mean = float(pd.to_numeric(baseline_df[col_name], errors="coerce").mean())
            c_mean = float(pd.to_numeric(current_df[col_name], errors="coerce").mean())
            direction = "increased" if c_mean >= b_mean else "decreased"
            reason = (
                f"'{col_name}' values shifted noticeably (average {direction} "
                f"from {b_mean:.2f} to {c_mean:.2f})."
            )
            impact = round(float(info.get("psi", 0.0)) / 0.25, 3)
            suggestions.append(
                f"Retrain your model by combining your baseline data with recent '{col_name}' "
                "examples so it adapts to the new value range."
            )
        else:
            b_top = str(baseline_df[col_name].dropna().astype(str).mode().iloc[0])
            c_top = str(current_df[col_name].dropna().astype(str).mode().iloc[0])
            reason = (
                f"'{col_name}' category mix changed (most common went from '{b_top}' to '{c_top}')."
            )
            impact = round(float(info.get("js_divergence", 0.0)) / 0.20, 3)
            suggestions.append(
                f"Include more recent examples of '{col_name}' categories in your training set "
                "and retrain the model."
            )

        plain_factors.append(
            {
                "factor": col_name,
                "severity": "High" if info.get("status") == "CRITICAL" else "Medium",
                "explanation": reason,
                "impact": impact,
            }
        )

    plain_factors.sort(key=lambda item: float(item["impact"]), reverse=True)

    target_drift = drift_results.get("target_drift")
    if target_drift and target_drift.get("status") != "OK":
        plain_factors.append(
            {
                "factor": f"{resolved_target} (target outcome)",
                "severity": "High" if target_drift["status"] == "CRITICAL" else "Medium",
                "explanation": (
                    f"The overall rate of '{resolved_target}' outcomes in your new data "
                    "is different from your training data."
                ),
                "impact": round(float(target_drift["js_divergence"]) / 0.15, 3),
            }
        )
        suggestions.append(
            f"Rebalance your training data or adjust your model's decision threshold to match "
            f"the new '{resolved_target}' outcome rate."
        )

    if performance_summary and performance_summary["dropped"]:
        headline = (
            f"Model {performance_summary['metric_name']} dropped from "
            f"{performance_summary['baseline_score_pct']}% to "
            f"{performance_summary['current_score_pct']}% "
            f"({performance_summary['delta_pct']:+.2f}%)."
        )
        health_status = "ATTENTION_NEEDED"
    elif plain_factors:
        headline = (
            f"Warning: {len(plain_factors)} input factor(s) changed compared to your baseline data."
        )
        health_status = "ATTENTION_NEEDED"
    else:
        if performance_summary:
            headline = (
                f"Healthy: Model {performance_summary['metric_name']} is stable at "
                f"{performance_summary['current_score_pct']}%."
            )
        else:
            headline = "Healthy: Your new dataset matches your baseline training data."
        health_status = "HEALTHY"

    if not suggestions:
        suggestions.append(
            "Your model and input data look healthy—no retraining or changes needed right now."
        )

    visuals = _build_visual_distributions(baseline_df, current_df, columns_spec)
    enriched_technical = dict(drift_results)
    enriched_technical["visual_distributions"] = visuals

    return {
        "health_status": health_status,
        "headline": headline,
        "baseline_rows": len(baseline_df),
        "current_rows": len(current_df),
        "target_column": resolved_target,
        "model_used": model_bytes is not None,
        "performance": performance_summary,
        "changing_factors": plain_factors[:5],
        "improvement_suggestions": list(dict.fromkeys(suggestions)),
        "technical_details": enriched_technical,
    }