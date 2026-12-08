from enum import Enum
from typing import Any

import numpy as np
import pandas as pd


class SimulationScenario(str, Enum):
    CLEAN = "clean"
    COVARIATE_SHIFT = "covariate_shift"
    MISSINGNESS_SPIKE = "missingness_spike"
    LABEL_DRIFT = "label_drift"


def generate_simulated_dataframe(
    columns_spec: dict[str, str],
    row_count: int,
    scenario: SimulationScenario,
    severity: float = 0.5,
    random_seed: int = 42,
    baseline_df: pd.DataFrame | None = None,
    target_column: str | None = None,
    id_column: str | None = None,
    prediction_id_column: str | None = None,
    positive_class: str | None = None,
) -> pd.DataFrame:
    """Generate a deterministic synthetic DataFrame matching a schema under a chosen scenario."""
    rng = np.random.default_rng(random_seed)
    data: dict[str, Any] = {}

    if id_column and id_column not in columns_spec:
        data[id_column] = [f"SIM_{i:06d}" for i in range(1, row_count + 1)]

    if prediction_id_column and prediction_id_column not in columns_spec:
        data[prediction_id_column] = [
            f"PRED_{random_seed}_{i:06d}" for i in range(1, row_count + 1)
        ]

    for col_name, logical_type in columns_spec.items():
        if logical_type == "numeric":
            mean = 50.0
            std = 15.0
            if baseline_df is not None and col_name in baseline_df.columns:
                clean_series = pd.to_numeric(baseline_df[col_name], errors="coerce").dropna()
                if not clean_series.empty:
                    mean = float(clean_series.mean())
                    std = float(clean_series.std(ddof=1)) if len(clean_series) > 1 else 1.0
                    if std <= 0.0:
                        std = 1.0

            if scenario == SimulationScenario.COVARIATE_SHIFT:
                shifted_mean = mean + (severity * 2.5 * std)
                shifted_std = std * (1.0 + 0.5 * severity)
                values = rng.normal(loc=shifted_mean, scale=shifted_std, size=row_count)
            else:
                values = rng.normal(loc=mean, scale=std, size=row_count)

            series = pd.Series(np.round(values, 4), dtype="float64")

            if scenario == SimulationScenario.MISSINGNESS_SPIKE:
                missing_rate = min(0.85, max(0.05, 0.15 + 0.55 * severity))
                mask = rng.random(size=row_count) < missing_rate
                series = series.mask(mask)

            data[col_name] = series

        elif logical_type == "categorical":
            categories = ["cat_A", "cat_B", "cat_C"]
            probs = np.array([0.5, 0.3, 0.2], dtype="float64")

            if baseline_df is not None and col_name in baseline_df.columns:
                vc = baseline_df[col_name].dropna().astype(str).value_counts(normalize=True)
                if not vc.empty:
                    categories = vc.index.tolist()
                    probs = vc.to_numpy(dtype="float64")

            if scenario == SimulationScenario.COVARIATE_SHIFT and len(categories) > 1:
                # Re-weight probabilities toward the last category proportional to severity
                target_probs = np.zeros_like(probs)
                target_probs[-1] = 1.0
                probs = (1.0 - severity * 0.8) * probs + (severity * 0.8) * target_probs
                probs = probs / probs.sum()

            chosen = rng.choice(categories, size=row_count, p=probs)
            cat_series = pd.Series(chosen, dtype="object")

            if scenario == SimulationScenario.MISSINGNESS_SPIKE:
                missing_rate = min(0.85, max(0.05, 0.15 + 0.55 * severity))
                mask = rng.random(size=row_count) < missing_rate
                cat_series = cat_series.mask(mask)

            data[col_name] = cat_series

        elif logical_type == "boolean":
            p_true = 0.5
            if baseline_df is not None and col_name in baseline_df.columns:
                clean_bool = baseline_df[col_name].dropna()
                if not clean_bool.empty:
                    truthy = clean_bool.isin({True, 1, "1", "true", "True"})
                    p_true = float(truthy.mean())

            if scenario == SimulationScenario.COVARIATE_SHIFT:
                direction = 1.0 if p_true < 0.5 else -1.0
                p_true = min(0.98, max(0.02, p_true + (0.4 * severity * direction)))

            bool_vals = rng.random(size=row_count) < p_true
            data[col_name] = pd.Series(bool_vals, dtype="bool")

    if target_column and target_column not in data:
        pos_label = str(positive_class) if positive_class is not None else "1"
        neg_label = "0" if pos_label != "0" else "1"
        pos_rate = 0.25

        if baseline_df is not None and target_column in baseline_df.columns:
            vc = baseline_df[target_column].dropna().astype(str).value_counts(normalize=True)
            if pos_label in vc.index:
                pos_rate = float(vc[pos_label])
            if len(vc.index) >= 2:
                others = [c for c in vc.index if c != pos_label]
                if others:
                    neg_label = str(others[0])

        if scenario == SimulationScenario.LABEL_DRIFT:
            direction = 1.0 if pos_rate < 0.5 else -1.0
            pos_rate = min(0.95, max(0.05, pos_rate + direction * 0.45 * severity))

        draws = rng.random(size=row_count) < pos_rate
        data[target_column] = [pos_label if flag else neg_label for flag in draws]

    return pd.DataFrame(data)
