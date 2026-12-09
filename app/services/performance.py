from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

EPSILON = 1e-7


def _normalize_binary_labels(
    series: pd.Series, positive_class: str = "1"
) -> NDArray[Any]:
    """Convert target labels into a binary {0, 1} float array."""
    pos_str = str(positive_class).strip()
    truthy = {pos_str, "1", "true", "True", "yes", "Yes"}
    return np.array(
        [1.0 if str(val).strip() in truthy else 0.0 for val in series],
        dtype="float64",
    )


def compute_classification_metrics(
    y_true: NDArray[Any],
    y_score: NDArray[Any],
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute Accuracy, Precision, Recall, F1, Brier Score, and Log Loss in pure NumPy."""
    probs = np.clip(y_score.astype("float64"), EPSILON, 1.0 - EPSILON)
    preds = (probs >= threshold).astype("float64")
    truth = y_true.astype("float64")

    tp = float(np.sum((preds == 1.0) & (truth == 1.0)))
    tn = float(np.sum((preds == 0.0) & (truth == 0.0)))
    fp = float(np.sum((preds == 1.0) & (truth == 0.0)))
    fn = float(np.sum((preds == 0.0) & (truth == 1.0)))

    total = max(1.0, float(len(truth)))
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    brier = float(np.mean((probs - truth) ** 2))
    log_loss = float(-np.mean(truth * np.log(probs) + (1.0 - truth) * np.log(1.0 - probs)))

    return {
        "sample_count": float(len(truth)),
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "brier_score": round(brier, 6),
        "log_loss": round(log_loss, 6),
    }


def evaluate_model_performance(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    target_column: str,
    prediction_column: str,
    positive_class: str = "1",
    join_key: str | None = None,
    ground_truth_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate baseline vs. current model performance, optionally joining delayed ground truth."""
    if prediction_column not in baseline_df.columns or prediction_column not in current_df.columns:
        raise ValueError(f"Prediction column '{prediction_column}' missing from dataset(s)")

    if target_column not in baseline_df.columns:
        raise ValueError(f"Target column '{target_column}' missing from baseline dataset")

    base_valid = baseline_df[[target_column, prediction_column]].dropna()
    if base_valid.empty:
        raise ValueError("Baseline dataset has no valid target/prediction pairs")

    y_true_base = _normalize_binary_labels(base_valid[target_column], positive_class)
    y_score_base = pd.to_numeric(base_valid[prediction_column], errors="coerce").to_numpy(
        dtype="float64"
    )
    base_metrics = compute_classification_metrics(y_true_base, y_score_base)

    # Resolve current ground truth either via explicit join or directly from current_df
    if ground_truth_df is not None:
        if (
            not join_key
            or join_key not in current_df.columns
            or join_key not in ground_truth_df.columns
        ):
            raise ValueError("Valid join_key required in both current and ground-truth datasets")

        merged = pd.merge(
            current_df[[join_key, prediction_column]],
            ground_truth_df[[join_key, target_column]],
            on=join_key,
            how="inner",
        ).dropna()
    else:
        if target_column not in current_df.columns:
            raise ValueError(
                f"Target column '{target_column}' missing from current dataset "
                "and no ground_truth_dataset_id provided"
            )
        merged = current_df[[target_column, prediction_column]].dropna()

    if merged.empty:
        raise ValueError("No overlapping ground-truth and prediction rows found for evaluation")

    y_true_curr = _normalize_binary_labels(merged[target_column], positive_class)
    y_score_curr = pd.to_numeric(merged[prediction_column], errors="coerce").to_numpy(
        dtype="float64"
    )
    curr_metrics = compute_classification_metrics(y_true_curr, y_score_curr)

    f1_delta = round(curr_metrics["f1"] - base_metrics["f1"], 6)
    brier_delta = round(curr_metrics["brier_score"] - base_metrics["brier_score"], 6)

    if f1_delta <= -0.12 or brier_delta >= 0.07:
        perf_status = "CRITICAL"
    elif f1_delta <= -0.05 or brier_delta >= 0.03:
        perf_status = "WARN"
    else:
        perf_status = "OK"

    return {
        "status": perf_status,
        "prediction_column": prediction_column,
        "joined_rows": len(merged),
        "baseline_metrics": base_metrics,
        "current_metrics": curr_metrics,
        "f1_delta": f1_delta,
        "brier_delta": brier_delta,
    }


def build_root_cause_explanation(results: dict[str, Any]) -> dict[str, Any]:
    """Rank top drift/quality drivers and generate actionable remediation recommendations."""
    ranked_drivers: list[dict[str, Any]] = []
    recommendations: list[str] = []

    features: dict[str, Any] = results.get("features", {})
    for feat_name, info in features.items():
        if info.get("status") == "OK":
            continue

        if info.get("logical_type") == "numeric":
            psi = float(info.get("psi", 0.0))
            miss_delta = float(info.get("missing_delta_pct", 0.0))
            impact = round(max(psi / 0.25, miss_delta / 15.0), 4)
            primary_signal = (
                f"Missingness +{miss_delta:.1f}%"
                if info.get("quality_status") != "OK"
                else f"PSI={psi:.3f}, KS={info.get('ks_statistic', 0.0):.3f}"
            )
        else:
            js = float(info.get("js_divergence", 0.0))
            miss_delta = float(info.get("missing_delta_pct", 0.0))
            impact = round(max(js / 0.20, miss_delta / 15.0), 4)
            primary_signal = (
                f"Missingness +{miss_delta:.1f}%"
                if info.get("quality_status") != "OK"
                else f"JS={js:.3f}"
            )

        ranked_drivers.append(
            {
                "feature": feat_name,
                "status": info.get("status", "WARN"),
                "impact_score": impact,
                "signal": primary_signal,
            }
        )

        if info.get("quality_status") != "OK":
            recommendations.append(
                f"Inspect upstream ETL/ingestion pipeline for '{feat_name}' "
                f"(null rate jumped +{info.get('missing_delta_pct', 0.0):.1f}%)."
            )
        elif info.get("drift_status") == "CRITICAL":
            recommendations.append(
                f"Feature '{feat_name}' shifted severely ({primary_signal}); "
                "evaluate feature re-scaling or retraining on recent window."
            )

    ranked_drivers.sort(key=lambda item: float(item["impact_score"]), reverse=True)

    target_drift = results.get("target_drift")
    if target_drift and target_drift.get("status") != "OK":
        recommendations.append(
            f"Target class balance shifted (JS={target_drift['js_divergence']:.3f}); "
            "recalibrate decision thresholds or update class prior weights."
        )

    perf = results.get("performance")
    if perf and perf.get("status") != "OK":
        recommendations.append(
            f"Model performance degraded (F1 delta={perf['f1_delta']:+.3f}, "
            f"Brier delta={perf['brier_delta']:+.3f}); trigger shadow retraining."
        )

    if not recommendations:
        recommendations.append(
            "No intervention required; continue scheduled batch monitoring."
        )

    return {
        "top_drivers": ranked_drivers[:5],
        "recommendations": recommendations,
    }
