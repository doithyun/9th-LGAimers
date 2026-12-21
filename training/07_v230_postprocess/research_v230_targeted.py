from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import research_v230_vectorized as rv


ROOT = Path(__file__).resolve().parent


def rolling_group(frame, columns, shrink):
    key = rv.make_key(frame, columns)
    return rv.fold_group_correction(frame, key, shrink)


def evaluate_combo(frame, correction):
    return rv.segment_gains(frame, correction, 1.0)


def group_state(frame, columns, shrink):
    key = rv.make_key(frame, columns)
    residual = frame["control_success"].to_numpy(float) - frame["prediction"].to_numpy(float)
    table = pd.DataFrame({"key": key, "residual": residual}).groupby("key")["residual"].agg(["sum", "count"])
    global_residual = float(residual.mean())
    table["correction"] = (table["sum"] - table["count"] * global_residual) / (table["count"] + shrink)
    return global_residual, table.sort_index()


def fold_count_tables(frame, shrink=500.0):
    key = rv.make_key(frame, ["game_type", "count"])
    residual = frame["control_success"].to_numpy(float) - frame["prediction"].to_numpy(float)
    months = frame["game_month"].to_numpy()
    parts = []
    for train_months, _, name in rv.FOLDS:
        mask = np.isin(months, train_months)
        temp = pd.DataFrame({"key": key[mask], "residual": residual[mask]})
        grouped = temp.groupby("key")["residual"].agg(["sum", "count"])
        global_residual = temp.residual.mean()
        grouped[name] = (grouped["sum"] - grouped["count"] * global_residual) / (grouped["count"] + shrink)
        parts.append(grouped[[name]])
    _, full = group_state(frame, ["game_type", "count"], shrink)
    parts.append(full[["correction"]].rename(columns={"correction": "full_2024"}))
    table = pd.concat(parts, axis=1)
    table.to_csv(ROOT / "v230_count_state_stability.csv")
    return table


def combo_search(frame):
    count150 = rolling_group(frame, ["game_type", "count"], 150.0)
    count500 = rolling_group(frame, ["game_type", "count"], 500.0)
    count1500 = rolling_group(frame, ["game_type", "count"], 1500.0)
    predcount500 = rolling_group(frame, ["game_type", "pred10", "count"], 500.0)
    predcount1500 = rolling_group(frame, ["game_type", "pred10", "count"], 1500.0)
    ridge_report, ridge_cache, _ = rv.ridge_search(frame)
    ridge03 = ridge_cache[0.3]
    ridge10 = ridge_cache[1.0]
    signals = {
        "count150": count150,
        "count500": count500,
        "count1500": count1500,
        "predcount500": predcount500,
        "predcount1500": predcount1500,
        "ridge03": ridge03,
        "ridge10": ridge10,
    }
    rows = []
    for count_name in ("count150", "count500", "count1500"):
        for count_weight in (0.25, 0.40, 0.50, 0.60):
            for pred_name in (None, "predcount500", "predcount1500"):
                for pred_weight in ((0.0,) if pred_name is None else (0.10, 0.20, 0.30)):
                    for ridge_name in (None, "ridge03", "ridge10"):
                        for ridge_weight in ((0.0,) if ridge_name is None else (0.10, 0.20, 0.30)):
                            correction = count_weight * signals[count_name]
                            if pred_name:
                                correction = correction + pred_weight * signals[pred_name]
                            if ridge_name:
                                correction = correction + ridge_weight * signals[ridge_name]
                            overall, gains = evaluate_combo(frame, correction)
                            rows.append({
                                "count": count_name, "count_weight": count_weight,
                                "predcount": pred_name or "none", "predcount_weight": pred_weight,
                                "ridge": ridge_name or "none", "ridge_weight": ridge_weight,
                                "gain_all": overall, "gain_jun": gains[0], "gain_julaug": gains[1],
                                "gain_late": gains[2], "min_gain": min(gains),
                                "robust": overall + 0.35 * min(gains),
                            })
    report = pd.DataFrame(rows).sort_values(["robust", "gain_all"], ascending=False)
    report.to_csv(ROOT / "v230_targeted_combo_report.csv", index=False)
    return report


def historical_count_structure():
    usecols = ["season", "game_type", "balls_before", "strikes_before", "control_success", "asof_pitcher_success_rate"]
    parts = []
    for chunk in pd.read_csv(rv.TRAIN_PATH, usecols=usecols, chunksize=300_000, encoding="utf-8-sig"):
        chunk["count"] = chunk["balls_before"].astype(str) + "_" + chunk["strikes_before"].astype(str)
        chunk["anchor"] = pd.to_numeric(chunk["asof_pitcher_success_rate"], errors="coerce")
        chunk["residual"] = chunk["control_success"] - chunk["anchor"]
        grouped = (
            chunk.groupby(["season", "game_type", "count"])["residual"]
            .agg(sum="sum", n="count")
            .reset_index()
        )
        parts.append(grouped)
    table = pd.concat(parts).groupby(["season", "game_type", "count"])[["sum", "n"]].sum().reset_index()
    table["residual"] = table["sum"] / table["n"]
    wide = table.pivot_table(index=["game_type", "count"], columns="season", values="residual")
    wide.to_csv(ROOT / "v230_count_historical_structure.csv")
    correlations = wide.corr().to_dict()
    (ROOT / "v230_count_historical_correlations.json").write_text(json.dumps(correlations, indent=2), encoding="utf-8")
    return wide, correlations


def main():
    frame = rv.add_keys(rv.load_context(rv.reconstruct()))
    stability = fold_count_tables(frame)
    print("Count state stability:\n", stability.to_string())
    print("Fold-state correlations:\n", stability.corr().to_string())
    report = combo_search(frame)
    print("Top combined candidates:\n", report.head(25).to_string(index=False))
    wide, correlations = historical_count_structure()
    print("Historical anchor residual correlations:\n", pd.DataFrame(correlations).to_string())


if __name__ == "__main__":
    main()
