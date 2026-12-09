from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

EPSILON = 1e-6


def _status_rank(status: str) -> int:
    return {"OK": 0, "WARN": 1, "CRITICAL": 2}.get(status, 0)


def _max_status(statuses: list[str]) -> str:
    if not statuses:
        return "OK"
    return max(statuses, key=_status_rank)


def compute_psi(baseline: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between two numeric series."""
    base_clean = pd.to_numeric(baseline, errors="coerce").dropna().to_numpy(dtype="float64")
    curr_clean = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype="float64")

    if len(base_clean) == 0 or len(curr_clean) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(base_clean, quantiles)
    edges = np.unique(edges)

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    base_counts, _ = np.histogram(base_clean, bins=edges)
    curr_counts, _ = np.histogram(curr_clean, bins=edges)

    base_pct = np.clip(base_counts / len(base_clean), EPSILON, 1.0)
    curr_pct = np.clip(curr_counts / len(curr_clean), EPSILON, 1.0)

    psi = float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))
    return round(max(0.0, psi), 6)


def compute_ks_statistic(baseline: pd.Series, current: pd.Series) -> float:
    """Compute two-sample Kolmogorov-Smirnov (KS) statistic using empirical CDFs."""
    base_clean = np.sort(
        pd.to_numeric(baseline, errors="coerce").dropna().to_numpy(dtype="float64")
    )
    curr_clean = np.sort(
        pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype="float64")
    )

    if len(base_clean) == 0 or len(curr_clean) == 0:
        return 0.0

    combined = np.sort(np.concatenate([base_clean, curr_clean]))
    cdf_base = np.searchsorted(base_clean, combined, side="right") / len(base_clean)
    cdf_curr = np.searchsorted(curr_clean, combined, side="right") / len(curr_clean)

    ks_stat = float(np.max(np.abs(cdf_base - cdf_curr)))
    return round(ks_stat, 6)


def compute_js_divergence(baseline: pd.Series, current: pd.Series) -> float:
    """Compute base-2 Jensen-Shannon (JS) divergence (bounded in [0, 1])."""
    base_clean = baseline.dropna().astype(str)
    curr_clean = current.dropna().astype(str)

    if len(base_clean) == 0 or len(curr_clean) == 0:
        return 0.0

    base_vc = base_clean.value_counts(normalize=True)
    curr_vc = curr_clean.value_counts(normalize=True)

    categories = sorted(set(base_vc.index) | set(curr_vc.index))
    p = np.array([float(base_vc.get(cat, 0.0)) for cat in categories], dtype="float64")
    q = np.array([float(curr_vc.get(cat, 0.0)) for cat in categories], dtype="float64")

    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a: NDArray[Any], b: NDArray[Any]) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    js = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    return round(float(np.clip(js, 0.0, 1.0)), 6)


def evaluate_drift_and_quality(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns_spec: dict[str, str],
    target_column: str | None = None,
) -> dict[str, Any]:
    """Compare baseline and current DataFrames for feature drift, quality, and target drift."""
    feature_results: dict[str, Any] = {}
    all_statuses: list[str] = []
    drifted_count = 0
    findings: list[str] = []

    for col_name, logical_type in columns_spec.items():
        if col_name not in baseline_df.columns or col_name not in current_df.columns:
            continue

        base_s = baseline_df[col_name]
        curr_s = current_df[col_name]

        base_miss_pct = round(float(base_s.isna().mean() * 100.0), 4) if len(base_s) > 0 else 0.0
        curr_miss_pct = round(float(curr_s.isna().mean() * 100.0), 4) if len(curr_s) > 0 else 0.0
        miss_delta = round(curr_miss_pct - base_miss_pct, 4)

        if miss_delta >= 15.0:
            quality_status = "CRITICAL"
            findings.append(
                f"Feature '{col_name}' missingness spiked by +{miss_delta:.1f}% "
                f"({base_miss_pct:.1f}% -> {curr_miss_pct:.1f}%)."
            )
        elif miss_delta >= 5.0:
            quality_status = "WARN"
            findings.append(
                f"Feature '{col_name}' missingness increased by +{miss_delta:.1f}% "
                f"({base_miss_pct:.1f}% -> {curr_miss_pct:.1f}%)."
            )
        else:
            quality_status = "OK"

        col_entry: dict[str, Any] = {
            "logical_type": logical_type,
            "baseline_missing_pct": base_miss_pct,
            "current_missing_pct": curr_miss_pct,
            "missing_delta_pct": miss_delta,
            "quality_status": quality_status,
        }

        if logical_type == "numeric":
            psi = compute_psi(base_s, curr_s)
            ks = compute_ks_statistic(base_s, curr_s)

            if psi >= 0.25 or ks >= 0.30:
                drift_status = "CRITICAL"
                findings.append(
                    f"Numeric feature '{col_name}' shows critical distribution drift "
                    f"(PSI={psi:.3f}, KS={ks:.3f})."
                )
            elif psi >= 0.10 or ks >= 0.15:
                drift_status = "WARN"
                findings.append(
                    f"Numeric feature '{col_name}' shows moderate distribution drift "
                    f"(PSI={psi:.3f}, KS={ks:.3f})."
                )
            else:
                drift_status = "OK"

            col_entry["psi"] = psi
            col_entry["ks_statistic"] = ks
            col_entry["drift_status"] = drift_status
        else:
            js = compute_js_divergence(base_s, curr_s)
            if js >= 0.20:
                drift_status = "CRITICAL"
                findings.append(
                    f"Categorical/boolean feature '{col_name}' shows critical shift "
                    f"(JS divergence={js:.3f})."
                )
            elif js >= 0.10:
                drift_status = "WARN"
                findings.append(
                    f"Categorical/boolean feature '{col_name}' shows moderate shift "
                    f"(JS divergence={js:.3f})."
                )
            else:
                drift_status = "OK"

            col_entry["js_divergence"] = js
            col_entry["drift_status"] = drift_status

        combined_status = _max_status([quality_status, drift_status])
        col_entry["status"] = combined_status
        all_statuses.append(combined_status)
        if combined_status != "OK":
            drifted_count += 1

        feature_results[col_name] = col_entry

    target_drift: dict[str, Any] | None = None
    if (
        target_column
        and target_column in baseline_df.columns
        and target_column in current_df.columns
    ):
        target_js = compute_js_divergence(baseline_df[target_column], current_df[target_column])
        if target_js >= 0.15:
            target_status = "CRITICAL"
            findings.append(
                f"Target column '{target_column}' exhibits critical label drift "
                f"(JS divergence={target_js:.3f})."
            )
        elif target_js >= 0.05:
            target_status = "WARN"
            findings.append(
                f"Target column '{target_column}' exhibits moderate label drift "
                f"(JS divergence={target_js:.3f})."
            )
        else:
            target_status = "OK"

        target_drift = {
            "target_column": target_column,
            "js_divergence": target_js,
            "status": target_status,
        }
        all_statuses.append(target_status)

    overall_status = _max_status(all_statuses)
    if not findings:
        findings.append(
            "All monitored features and data quality metrics remain within baseline bounds."
        )

    return {
        "overall_status": overall_status,
        "drifted_feature_count": drifted_count,
        "total_feature_count": len(feature_results),
        "features": feature_results,
        "target_drift": target_drift,
        "findings": findings,
    }
