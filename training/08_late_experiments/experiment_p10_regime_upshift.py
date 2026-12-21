from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import experiment_p8_r_group_tuning as p8


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "p10_regime_upshift_grid.csv"


def bss(y: np.ndarray, p: np.ndarray) -> float:
    rate = float(np.mean(y))
    return float(100000.0 * (1.0 - np.mean((p - y) ** 2) / (rate * (1.0 - rate))))


def main() -> None:
    rows = p8.load_features()
    y = rows["control_success"].to_numpy(np.float64)
    base = rows["p1_base"].to_numpy(np.float64)
    current = pd.to_numeric(
        rows["asof_pitcher_success_rate"], errors="coerce"
    ).fillna(0.5).to_numpy(np.float64)
    current_n = pd.to_numeric(
        rows["asof_pitcher_n"], errors="coerce"
    ).fillna(0.0).clip(lower=0.0).to_numpy(np.float64)
    # The validation feature state is frozen from official 2023 R rows.
    prior_global = 0.503118
    prior = prior_global + pd.to_numeric(
        rows["prev_f_pitcher_centered"], errors="coerce"
    ).fillna(0.0).to_numpy(np.float64)
    improvement = np.clip(current - prior, 0.0, 0.08)

    groups = rows["pitcher_id"].astype(str).to_numpy()
    folds = list(GroupKFold(n_splits=3).split(rows, groups=groups))
    base_score = bss(y, base)
    records = []
    for k in (100.0, 300.0, 600.0):
        reliability = current_n / (current_n + k)
        raw = reliability * improvement
        for alpha in (0.05, 0.10, 0.15, 0.20, 0.30):
            correction = np.minimum(alpha * raw, 0.012)
            pred = np.clip(base + correction, 1e-5, 1.0 - 1e-5)
            gains = [
                bss(y[valid], pred[valid]) - bss(y[valid], base[valid])
                for _, valid in folds
            ]
            empirical_mse_gain = float(
                np.mean((base - y) ** 2) - np.mean((pred - y) ** 2)
            )
            mean_correction = float(correction.mean())
            break_even = (
                max(0.0, -empirical_mse_gain) / (2.0 * mean_correction)
                if mean_correction > 0
                else np.inf
            )
            row = {
                "k": k,
                "alpha": alpha,
                "mean_correction": mean_correction,
                "p95_correction": float(np.quantile(correction, 0.95)),
                "max_correction": float(correction.max()),
                "gain_2024": bss(y, pred) - base_score,
                "fold_min_2024": min(gains),
                "break_even_uniform_rate_increase": break_even,
            }
            for delta in (0.003, 0.005, 0.010):
                expected_mse_gain = empirical_mse_gain + 2.0 * delta * mean_correction
                rate = float(y.mean() + delta)
                row[f"expected_gain_rate_plus_{delta:.3f}"] = (
                    100000.0 * expected_mse_gain / (rate * (1.0 - rate))
                )
            records.append(row)
    result = pd.DataFrame(records)
    result.to_csv(OUT, index=False)
    print(result.sort_values("expected_gain_rate_plus_0.005", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
