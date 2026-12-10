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
) -> tuple[str | None, bool]:
    """Resolve target column and report whether shifted data has ground-truth labels."""
    base_cols = set(baseline_df.columns)
    curr_cols = set(current_df.columns)

    if explicit_target and explicit_target.strip():
        col = explicit_target.strip()
        if col not in base_cols:
            raise ValueError(f"Target column '{col}' was not found in your training CSV.")
        has_curr_labels = col in curr_cols and not current_df[col].isna().all()
        return col, has_curr_labels

    candidates = ["target", "label", "y", "churn", "default", "is_fraud", "outcome", "class"]
    base_lower: dict[str, str] = {str(c).lower(): str(c) for c in base_cols}
    for cand in candidates:
        if cand in base_lower:
            col = base_lower[cand]
            has_curr_labels = col in curr_cols and not current_df[col].isna().all()
            return col, has_curr_labels
    return None, False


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


def _is_classification_target(series: pd.Series) -> bool:
    is_numeric = pd.api.types.is_numeric_dtype(series)
    unique_vals = series.dropna().unique()
    return (not is_numeric) or (len(unique_vals) <= 15)


def _compute_row_errors(
    y_true: pd.Series,
    y_pred: NDArray[Any],
    is_classification: bool,
) -> NDArray[Any]:
    """Return 1.0 where prediction is wrong (or high relative error for regression)."""
    if is_classification:
        unique_vals = y_true.dropna().unique()
        if np.issubdtype(y_pred.dtype, np.floating) and len(unique_vals) == 2:
            pos_class = sorted(unique_vals, key=lambda v: str(v))[-1]
            y_bin = np.array([1 if v == pos_class else 0 for v in y_true])
            p_bin = (y_pred >= 0.5).astype(int)
            return np.asarray(p_bin != y_bin, dtype="float64")
        y_str = y_true.astype(str).to_numpy()
        p_str = pd.Series(y_pred).astype(str).to_numpy()
        return np.asarray(p_str != y_str, dtype="float64")

    yt = pd.to_numeric(y_true, errors="coerce").to_numpy(dtype="float64")
    yp = y_pred.astype("float64")
    scale = max(float(np.std(yt)), 1e-6)
    return np.asarray(np.abs(yt - yp) > (0.5 * scale), dtype="float64")

def _score_labeled_pair(
    y_true_base: pd.Series,
    y_pred_base: NDArray[Any],
    y_true_curr: pd.Series,
    y_pred_curr: NDArray[Any],
) -> tuple[dict[str, Any], NDArray[Any]]:
    """Compute Accuracy % (classification) or R2 Fit % (regression) plus row error flags."""
    is_cls = _is_classification_target(y_true_base)
    curr_errors = _compute_row_errors(y_true_curr, y_pred_curr, is_cls)

    if is_cls:
        base_errors = _compute_row_errors(y_true_base, y_pred_base, True)
        base_acc = round(float((1.0 - np.mean(base_errors)) * 100.0), 2)
        curr_acc = round(float((1.0 - np.mean(curr_errors)) * 100.0), 2)
        delta = round(curr_acc - base_acc, 2)
        return (
            {
                "task_type": "classification",
                "metric_name": "Accuracy",
                "baseline_score_pct": base_acc,
                "current_score_pct": curr_acc,
                "delta_pct": delta,
                "dropped": delta <= -3.0,
                "wrong_rows_count": int(np.sum(curr_errors)),
                "right_rows_count": int(len(curr_errors) - np.sum(curr_errors)),
            },
            curr_errors,
        )

    yb = pd.to_numeric(y_true_base, errors="coerce").to_numpy(dtype="float64")
    yc = pd.to_numeric(y_true_curr, errors="coerce").to_numpy(dtype="float64")
    pb = y_pred_base.astype("float64")
    pc = y_pred_curr.astype("float64")

    def _r2_pct(y: NDArray[Any], p: NDArray[Any]) -> float:
        ss_res = float(np.sum((y - p) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot <= 1e-12:
            return 100.0 if ss_res <= 1e-12 else 0.0
        return round(float(np.clip((1.0 - (ss_res / ss_tot)) * 100.0, 0.0, 100.0)), 2)

    base_fit = _r2_pct(yb, pb)
    curr_fit = _r2_pct(yc, pc)
    delta = round(curr_fit - base_fit, 2)
    return (
        {
            "task_type": "regression",
            "metric_name": "Prediction Fit (R²)",
            "baseline_score_pct": base_fit,
            "current_score_pct": curr_fit,
            "delta_pct": delta,
            "dropped": delta <= -5.0,
            "wrong_rows_count": int(np.sum(curr_errors)),
            "right_rows_count": int(len(curr_errors) - np.sum(curr_errors)),
        },
        curr_errors,
    )


def _run_uploaded_model(
    model_bytes: bytes,
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[str, NDArray[Any], NDArray[Any], NDArray[Any] | None]:
    """Load any joblib/pickle ML model and run predictions + optional confidence scores."""
    try:
        model = joblib.load(io.BytesIO(model_bytes))
    except Exception as exc:
        raise ValueError(f"Could not load uploaded model file: {exc}") from exc

    if not hasattr(model, "predict"):
        raise ValueError("Uploaded model does not have a .predict() method.")

    model_class_name = type(model).__name__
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

    curr_confidence: NDArray[Any] | None = None
    if hasattr(model, "predict_proba"):
        try:
            probs = np.asarray(model.predict_proba(X_curr))
            if probs.ndim == 2:
                curr_confidence = np.max(probs, axis=1)
        except (ValueError, TypeError, AttributeError):
            curr_confidence = None

    return model_class_name, pred_base, pred_curr, curr_confidence


def _build_drilldown_visuals(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns_spec: dict[str, str],
    row_risk_flags: NDArray[Any] | None,
) -> dict[str, dict[str, Any]]:
    """Build grouped bar + error/risk line trend series for each feature column."""
    visuals: dict[str, dict[str, Any]] = {}
    for col, logical_type in columns_spec.items():
        b_miss = round(float(baseline_df[col].isna().mean() * 100.0), 2)
        c_miss = round(float(current_df[col].isna().mean() * 100.0), 2)

        if logical_type == "numeric":
            b_num = pd.to_numeric(baseline_df[col], errors="coerce")
            c_num = pd.to_numeric(current_df[col], errors="coerce")
            b_clean = b_num.dropna().to_numpy()
            c_clean = c_num.dropna().to_numpy()
            combined = (
                np.concatenate([b_clean, c_clean])
                if (len(b_clean) + len(c_clean))
                else np.array([0.0, 1.0])
            )
            lo, hi = float(np.min(combined)), float(np.max(combined))
            if hi <= lo:
                hi = lo + 1.0
            edges = np.linspace(lo, hi, 8)
            b_counts, _ = np.histogram(b_clean, bins=edges)
            c_counts, _ = np.histogram(c_clean, bins=edges)
            labels = [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(len(edges) - 1)]
            b_pct = [round(float(x / max(1, len(b_clean)) * 100.0), 2) for x in b_counts]
            c_pct = [round(float(x / max(1, len(c_clean)) * 100.0), 2) for x in c_counts]

            bin_error_rates: list[float] = []
            c_vals = c_num.to_numpy()
            for i in range(len(edges) - 1):
                if i == len(edges) - 2:
                    mask = (c_vals >= edges[i]) & (c_vals <= edges[i + 1])
                else:
                    mask = (c_vals >= edges[i]) & (c_vals < edges[i + 1])
                if row_risk_flags is not None and np.any(mask):
                    bin_error_rates.append(round(float(np.mean(row_risk_flags[mask]) * 100.0), 1))
                else:
                    bin_error_rates.append(0.0)

            visuals[col] = {
                "type": "numeric",
                "labels": labels,
                "baseline_pct": b_pct,
                "current_pct": c_pct,
                "error_rate_pct": bin_error_rates,
                "baseline_missing_pct": b_miss,
                "current_missing_pct": c_miss,
                "baseline_min": round(float(np.min(b_clean)), 2) if len(b_clean) else 0.0,
                "baseline_max": round(float(np.max(b_clean)), 2) if len(b_clean) else 0.0,
                "current_min": round(float(np.min(c_clean)), 2) if len(c_clean) else 0.0,
                "current_max": round(float(np.max(c_clean)), 2) if len(c_clean) else 0.0,
            }
        else:
            b_str = baseline_df[col].dropna().astype(str)
            c_str = current_df[col].dropna().astype(str)
            top_cats = list(pd.concat([b_str, c_str]).value_counts().head(8).index)
            b_vc = b_str.value_counts(normalize=True) * 100.0
            c_vc = c_str.value_counts(normalize=True) * 100.0

            cat_error_rates: list[float] = []
            c_full_str = current_df[col].astype(str).to_numpy()
            for cat in top_cats:
                mask = c_full_str == cat
                if row_risk_flags is not None and np.any(mask):
                    cat_error_rates.append(round(float(np.mean(row_risk_flags[mask]) * 100.0), 1))
                else:
                    cat_error_rates.append(0.0)

            visuals[col] = {
                "type": "categorical",
                "labels": top_cats,
                "baseline_pct": [round(float(b_vc.get(cat, 0.0)), 2) for cat in top_cats],
                "current_pct": [round(float(c_vc.get(cat, 0.0)), 2) for cat in top_cats],
                "error_rate_pct": cat_error_rates,
                "baseline_missing_pct": b_miss,
                "current_missing_pct": c_miss,
            }
    return visuals


def _build_model_recommendations(
    model_class_name: str | None,
    has_missing_spike: bool,
    has_extrapolation: bool,
    is_classification: bool,
    performance_dropped: bool,
) -> list[dict[str, str]]:
    """Suggest concrete model-family upgrades or pipeline changes tailored to failure geometry."""
    recs: list[dict[str, str]] = []
    cls_lower = (model_class_name or "").lower()

    if has_missing_spike:
        recs.append(
            {
                "title": "Add Missing-Value Handling or Switch to Native-NaN Models",
                "why": (
                    "Your new data has missing values that can break or distort standard models."
                ),
                "action": (
                    "Wrap your model in a scikit-learn Pipeline with SimpleImputer, or switch to "
                    "HistGradientBoostingClassifier / XGBoost / LightGBM which handle missing "
                    "values automatically."
                ),
            }
        )

    if any(k in cls_lower for k in ["linear", "logistic", "ridge", "lasso", "sgd", "svc"]):
        recs.append(
            {
                "title": "Upgrade From Linear Model to Tree Ensemble",
                "why": (
                    f"{model_class_name} assumes straight-line boundaries and struggles when "
                    "feature ranges or interactions shift suddenly."
                ),
                "action": (
                    "Try RandomForestClassifier / RandomForestRegressor or "
                    "HistGradientBoosting / XGBoost to capture non-linear thresholds."
                ),
            }
        )
    elif any(k in cls_lower for k in ["forest", "tree", "boost", "xgb", "lgbm", "catboost"]):
        if has_extrapolation:
            recs.append(
                {
                    "title": "Tree Extrapolation Limit Detected",
                    "why": (
                        f"{model_class_name} cannot predict beyond the min/max values seen in "
                        "your training CSV."
                    ),
                    "action": (
                        "Retrain with recent high/low examples included, or combine linear trend "
                        "features with Ridge / ElasticNet if values keep growing over time."
                    ),
                }
            )
        elif performance_dropped:
            recs.append(
                {
                    "title": "Retrain Ensemble With Sample Weights on Recent Data",
                    "why": f"{model_class_name} memorized old training patterns that shifted.",
                    "action": (
                        "Combine your training CSV with labeled recent rows, give recent rows 2x "
                        "sample_weight, and limit max_depth to prevent overfitting."
                    ),
                }
            )
    else:
        target_family = (
            "RandomForestClassifier or HistGradientBoostingClassifier"
            if is_classification
            else "RandomForestRegressor or HistGradientBoostingRegressor"
        )
        recs.append(
            {
                "title": f"Benchmark Against {target_family}",
                "why": (
                    "Tabular shifts often require regular retraining and balanced tree ensembles."
                ),
                "action": (
                    f"Train a {target_family} on combined baseline + recent data and compare "
                    "validation scores before deploying."
                ),
            }
        )

    return recs


def run_simple_analysis(
    baseline_bytes: bytes,
    current_bytes: bytes,
    model_bytes: bytes | None = None,
    target_column: str | None = None,
) -> dict[str, Any]:
    """Execute beginner-friendly end-to-end diagnostic, visual drill-down, and model advisor."""
    try:
        baseline_df = pd.read_csv(io.BytesIO(baseline_bytes))
        current_df = pd.read_csv(io.BytesIO(current_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read CSV file: {exc}") from exc

    if baseline_df.empty or current_df.empty:
        raise ValueError("Both training and new CSV files must contain at least one data row.")

    resolved_target, has_curr_labels = _detect_target_column(
        baseline_df, current_df, target_column
    )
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
        target_column=resolved_target if has_curr_labels else None,
    )

    model_class_name: str | None = None
    pred_base: NDArray[Any] | None = None
    pred_curr: NDArray[Any] | None = None
    curr_confidence: NDArray[Any] | None = None

    if model_bytes is not None:
        model_class_name, pred_base, pred_curr, curr_confidence = _run_uploaded_model(
            model_bytes=model_bytes,
            baseline_df=baseline_df,
            current_df=current_df,
            feature_cols=feature_cols,
        )
    elif existing_pred_col is not None:
        pred_base = baseline_df[existing_pred_col].to_numpy()
        pred_curr = current_df[existing_pred_col].to_numpy()

    performance_summary: dict[str, Any] | None = None
    row_risk_flags: NDArray[Any] | None = None
    is_classification = (
        _is_classification_target(baseline_df[resolved_target])
        if resolved_target is not None
        else True
    )

    if (
        resolved_target is not None
        and has_curr_labels
        and pred_base is not None
        and pred_curr is not None
    ):
        data_mode = "LABELED"
        data_mode_description = (
            f"Labeled Mode: Your shifted CSV includes '{resolved_target}', so exact prediction "
            "accuracy and failing rows were measured."
        )
        performance_summary, row_risk_flags = _score_labeled_pair(
            baseline_df[resolved_target],
            pred_base,
            current_df[resolved_target],
            pred_curr,
        )
    else:
        data_mode = "UNLABELED"
        data_mode_description = (
            "Unlabeled Mode: Your shifted CSV does not contain ground-truth answers yet, so "
            "MLGuard analyzed input shifts, prediction drift, and low-confidence rows."
        )
        if curr_confidence is not None:
            row_risk_flags = (curr_confidence < 0.65).astype(float)
        elif pred_base is not None and pred_curr is not None:
            b_mean_pred = float(np.mean(pd.to_numeric(pred_base, errors="coerce")))
            p_curr_num = pd.to_numeric(pred_curr, errors="coerce").to_numpy()
            b_std_pred = max(float(np.std(pd.to_numeric(pred_base, errors="coerce"))), 1e-6)
            row_risk_flags = (np.abs(p_curr_num - b_mean_pred) > 1.5 * b_std_pred).astype(float)

    visuals = _build_drilldown_visuals(baseline_df, current_df, columns_spec, row_risk_flags)

    # Build personalized failure stories + Pie chart share
    plain_factors: list[dict[str, Any]] = []
    suggestions: list[str] = []
    has_missing_spike = False
    has_extrapolation = False

    for col_name, info in drift_results.get("features", {}).items():
        if info.get("status") == "OK":
            continue

        v_info = visuals.get(col_name, {})
        miss_delta = float(info.get("missing_delta_pct", 0.0))
        if info.get("quality_status") != "OK":
            has_missing_spike = True
            reason = (
                f"'{col_name}' jumped to {info['current_missing_pct']:.1f}% missing values "
                f"(was {info['baseline_missing_pct']:.1f}% in training)."
            )
            impact = round(max(miss_delta / 15.0, 0.2), 3)
            suggestions.append(
                f"Clean missing values in '{col_name}' before running predictions."
            )
        elif info.get("logical_type") == "numeric":
            b_mean = float(pd.to_numeric(baseline_df[col_name], errors="coerce").mean())
            c_mean = float(pd.to_numeric(current_df[col_name], errors="coerce").mean())
            direction = "rose" if c_mean >= b_mean else "dropped"
            if (
                v_info.get("current_max", 0.0) > v_info.get("baseline_max", 0.0) * 1.15
                or v_info.get("current_min", 0.0) < v_info.get("baseline_min", 0.0) * 0.85
            ):
                has_extrapolation = True
            reason = (
                f"'{col_name}' average {direction} from {b_mean:.2f} to {c_mean:.2f} "
                f"(new range {v_info.get('current_min')} to {v_info.get('current_max')})."
            )
            impact = round(max(float(info.get("psi", 0.0)) / 0.25, 0.2), 3)
            suggestions.append(
                f"Retrain your model with recent '{col_name}' values so it learns the new range."
            )
        else:
            b_top = str(baseline_df[col_name].dropna().astype(str).mode().iloc[0])
            c_top = str(current_df[col_name].dropna().astype(str).mode().iloc[0])
            reason = (
                f"'{col_name}' shifted from mostly '{b_top}' to '{c_top}'."
            )
            impact = round(max(float(info.get("js_divergence", 0.0)) / 0.20, 0.2), 3)
            suggestions.append(
                f"Add more '{c_top}' examples for '{col_name}' to your training dataset."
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
    total_impact = sum(float(f["impact"]) for f in plain_factors) or 1.0
    for f in plain_factors:
        f["share_pct"] = round(float(f["impact"]) / total_impact * 100.0, 1)

    # Extract up to 10 sample failing / high-risk rows for user inspection
    failing_rows_preview: list[dict[str, Any]] = []
    if row_risk_flags is not None and np.any(row_risk_flags > 0):
        bad_indices = np.where(row_risk_flags > 0)[0][:10]
        for idx in bad_indices:
            row_dict: dict[str, Any] = {"Row #": int(idx) + 1}
            for col in feature_cols[:6]:
                val = current_df.iloc[int(idx)][col]
                row_dict[col] = "MISSING" if pd.isna(val) else val
            if pred_curr is not None:
                row_dict["Model Prediction"] = str(pred_curr[int(idx)])
            if has_curr_labels and resolved_target is not None:
                row_dict[f"Actual ({resolved_target})"] = str(
                    current_df.iloc[int(idx)][resolved_target]
                )
            elif curr_confidence is not None:
                row_dict["Confidence %"] = round(float(curr_confidence[int(idx)]) * 100.0, 1)
            failing_rows_preview.append(row_dict)

    perf_dropped = bool(performance_summary and performance_summary["dropped"])
    if perf_dropped and performance_summary is not None:
        headline = (
            f"Model {performance_summary['metric_name']} dropped from "
            f"{performance_summary['baseline_score_pct']}% to "
            f"{performance_summary['current_score_pct']}% "
            f"({performance_summary['delta_pct']:+.2f}%)."
        )
        health_status = "ATTENTION_NEEDED"
    elif plain_factors:
        headline = (
            f"Attention Needed: {len(plain_factors)} data factor(s) shifted compared to training."
        )
        health_status = "ATTENTION_NEEDED"
    else:
        headline = "Healthy: Your model and new dataset are aligned with training data."
        health_status = "HEALTHY"

    if not suggestions:
        suggestions.append("No immediate changes needed—your model is performing steadily.")

    model_recommendations = _build_model_recommendations(
        model_class_name=model_class_name,
        has_missing_spike=has_missing_spike,
        has_extrapolation=has_extrapolation,
        is_classification=is_classification,
        performance_dropped=perf_dropped,
    )

    return {
        "health_status": health_status,
        "headline": headline,
        "data_mode": data_mode,
        "data_mode_description": data_mode_description,
        "model_class_name": model_class_name,
        "baseline_rows": len(baseline_df),
        "current_rows": len(current_df),
        "target_column": resolved_target,
        "model_used": model_bytes is not None,
        "performance": performance_summary,
        "changing_factors": plain_factors[:6],
        "failing_rows": failing_rows_preview,
        "improvement_suggestions": list(dict.fromkeys(suggestions)),
        "model_recommendations": model_recommendations,
        "visual_distributions": visuals,
        "technical_details": drift_results,
    }