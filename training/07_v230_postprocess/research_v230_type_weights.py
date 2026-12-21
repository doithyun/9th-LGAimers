from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import research_v230_vectorized as rv


ROOT = Path(__file__).resolve().parent


def gain_quadratic(y, p, x):
    error = p - y
    rate = y.mean()
    reference = rate * (1.0 - rate)
    a = x.T @ x / len(x)
    b = x.T @ error / len(x)
    return a, b, reference


def gain(params, w):
    a, b, reference = params
    return -100000.0 * (2.0 * b @ w + w @ a @ w) / reference


def main():
    frame = rv.add_keys(rv.load_context(rv.reconstruct()))
    count = rv.fold_group_correction(
        frame, rv.make_key(frame, ["game_type", "count"]), 150.0
    )
    predcount = rv.fold_group_correction(
        frame, rv.make_key(frame, ["game_type", "pred10", "count"]), 500.0
    )
    gt = frame["game_type"].to_numpy()
    x = np.column_stack([
        count * (gt == "R"), count * (gt == "F"),
        predcount * (gt == "R"), predcount * (gt == "F"),
    ])
    y = frame["control_success"].to_numpy(float)
    p = frame["prediction"].to_numpy(float)
    month = frame["game_month"].to_numpy()
    fold_params = []
    for _, months, name in rv.FOLDS:
        mask = np.isin(month, months)
        fold_params.append((name, gain_quadratic(y[mask], p[mask], x[mask])))
    union = np.isin(month, rv.ROLLING_MONTHS)
    union_params = gain_quadratic(y[union], p[union], x[union])
    type_params = {
        game_type: gain_quadratic(y[union & (gt == game_type)], p[union & (gt == game_type)], x[union & (gt == game_type)])
        for game_type in ("R", "F")
    }

    rows = []
    for values in itertools.product(
        (0.20, 0.30, 0.40, 0.50, 0.60),
        (0.10, 0.20, 0.30, 0.40, 0.50, 0.60),
        (0.0, 0.05, 0.10, 0.15, 0.20, 0.25),
        (0.0, 0.05, 0.10, 0.15, 0.20, 0.25),
    ):
        w = np.asarray(values)
        folds = [gain(params, w) for _, params in fold_params]
        all_gain = gain(union_params, w)
        gain_r = gain(type_params["R"], w)
        gain_f = gain(type_params["F"], w)
        rows.append({
            "count_r": values[0], "count_f": values[1],
            "predcount_r": values[2], "predcount_f": values[3],
            "gain_all": all_gain, "gain_jun": folds[0], "gain_julaug": folds[1],
            "gain_late": folds[2], "gain_r": gain_r, "gain_f": gain_f,
            "min_fold": min(folds), "min_type": min(gain_r, gain_f),
            "robust": all_gain + 0.35 * min(folds) + 0.05 * min(gain_r, gain_f),
        })
    report = pd.DataFrame(rows)
    eligible = report[(report.min_fold >= 0) & (report.min_type >= 0)].sort_values(["robust", "gain_all"], ascending=False)
    report.sort_values(["robust", "gain_all"], ascending=False).to_csv(ROOT / "v230_type_weight_all.csv", index=False)
    eligible.to_csv(ROOT / "v230_type_weight_stable.csv", index=False)
    print(eligible.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
