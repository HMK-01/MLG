from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def main() -> None:
    out_dir = Path("demo_samples")
    out_dir.mkdir(exist_ok=True)

    rng = np.random.default_rng(42)

    # 1. Baseline training data (300 rows)
    base_tenure = rng.integers(12, 60, size=300)
    base_charges = rng.normal(55.0, 12.0, size=300).round(2)
    base_tickets = rng.poisson(1.2, size=300)
    base_churn = ((base_charges > 62.0) & (base_tickets >= 2)).astype(int)

    baseline_df = pd.DataFrame(
        {
            "tenure": base_tenure,
            "monthly_charges": base_charges,
            "support_tickets": base_tickets,
            "churn": base_churn,
        }
    )

    # 2. Train a RandomForestClassifier on baseline features
    feature_cols = ["tenure", "monthly_charges", "support_tickets"]
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(baseline_df[feature_cols], baseline_df["churn"])

    # 3. Shifted production data (300 rows) where pricing rose and behavior changed
    new_tenure = rng.integers(1, 24, size=300)
    new_charges = rng.normal(92.0, 15.0, size=300).round(2)
    new_tickets = rng.poisson(3.5, size=300)
    # Introduce 22% missing values in support_tickets + shifted churn pattern
    new_tickets_series = pd.Series(new_tickets, dtype="float64")
    missing_mask = rng.random(300) < 0.22
    new_tickets_series[missing_mask] = np.nan

    new_churn = (new_tenure < 8).astype(int)

    shifted_df = pd.DataFrame(
        {
            "tenure": new_tenure,
            "monthly_charges": new_charges,
            "support_tickets": new_tickets_series,
            "churn": new_churn,
        }
    )

    model_path = out_dir / "churn_model.joblib"
    base_path = out_dir / "baseline.csv"
    new_path = out_dir / "shifted_new.csv"

    joblib.dump(model, model_path)
    baseline_df.to_csv(base_path, index=False)
    shifted_df.to_csv(new_path, index=False)

    print(f"Created:\n- {model_path}\n- {base_path}\n- {new_path}")


if __name__ == "__main__":
    main()