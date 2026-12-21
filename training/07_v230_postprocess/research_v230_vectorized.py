from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data" / "train.csv"
ROLLING_MONTHS = np.array([6, 7, 8, 9, 10, 11])
FOLDS = [
    ([3, 4, 5], [6], "to_jun"),
    ([3, 4, 5, 6], [7, 8], "to_julaug"),
    ([3, 4, 5, 6, 7, 8], [9, 10, 11], "to_late"),
]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p) - np.log1p(-p)


def score(y, p):
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    rate = y.mean()
    return 100000.0 * (1.0 - np.mean((p - y) ** 2) / (rate * (1.0 - rate)))


def reconstruct():
    base = pd.read_csv(ROOT / "v112_component_oof.csv")
    seed = pd.read_csv(ROOT / "v113_f_seed_predictions.csv", usecols=["row_id", "seed_2026"])
    d4 = pd.read_csv(
        ROOT / "v120_noids_seed2026_predictions.csv",
        usecols=["row_id", "reg_d4_noids_s2026"],
    )
    d5 = pd.read_csv(ROOT / "v121_noids_family_predictions.csv", usecols=["row_id", "noids_d5"])
    frame = base.merge(seed, on="row_id", how="left").merge(d4, on="row_id", how="left").merge(d5, on="row_id", how="left")
    is_r = frame["game_type"].eq("R").to_numpy()
    month = frame["game_month"].to_numpy()
    base_p = frame["base"].to_numpy(np.float64)
    r_signal = frame["r_signal"].fillna(0.0).to_numpy(np.float64)
    r_prediction = sigmoid(logit(np.clip(base_p, 0.02, 0.98)) + 0.45 * r_signal + 0.008)
    id_expert = 0.5 * (frame["f_expert"].fillna(0.0).to_numpy() + frame["seed_2026"].fillna(0.0).to_numpy())
    noid_expert = 0.5 * (frame["reg_d4_noids_s2026"].fillna(0.0).to_numpy() + frame["noids_d5"].fillna(0.0).to_numpy())
    gate = np.where(month <= 6, 0.75, np.where(month <= 8, 0.50, 0.0))
    expert = (1.0 - gate) * id_expert + gate * noid_expert
    f_prediction = 0.4 * base_p + 0.6 * expert
    frame["prediction"] = np.where(is_r, r_prediction, f_prediction)
    return frame


USECOLS = [
    "row_id", "game_month", "inning", "top_bottom", "game_type",
    "balls_before", "strikes_before", "outs_before", "score_diff_pitcher_team",
    "runner_on_1b", "runner_on_2b", "runner_on_3b", "num_runners_on", "base_state",
    "home_win_expectancy", "away_win_expectancy", "li", "pitcher_id", "batter_id",
    "pitcher_hand", "batter_hand", "pitcher_team_id", "batter_team_id",
    "asof_pitcher_n", "asof_pitcher_success_rate", "asof_pitcher_reverse_rate",
    "asof_pitcher_middle_rate", "asof_pitcher_ball_rate", "asof_pitcher_strike_rate",
    "asof_pitcher_prev1_game_success_rate", "asof_pitcher_prev3_game_success_rate",
    "asof_pitcher_prev5_game_success_rate", "asof_pitcher_prev1_game_middle_rate",
    "asof_pitcher_prev3_game_middle_rate", "asof_pitcher_prev5_game_middle_rate",
    "asof_batter_n", "asof_batter_success_rate", "asof_batter_middle_rate",
    "asof_pitcher_pitchmix_n", "asof_pitcher_fastball_rate",
    "asof_pitcher_breaking_rate", "asof_pitcher_offspeed_rate",
]


def load_context(oof):
    ids = set(oof["row_id"])
    chunks = []
    for chunk in pd.read_csv(TRAIN_PATH, usecols=USECOLS, chunksize=250_000, encoding="utf-8-sig"):
        keep = chunk["row_id"].isin(ids)
        if keep.any():
            chunks.append(chunk.loc[keep].copy())
    context = pd.concat(chunks, ignore_index=True)
    frame = oof.merge(context, on=["row_id", "game_month", "game_type"], how="inner", validate="one_to_one")
    if len(frame) != len(oof):
        raise RuntimeError(f"join mismatch {len(frame)} != {len(oof)}")
    return frame


def cut(series, cuts):
    return pd.cut(pd.to_numeric(series, errors="coerce"), [-np.inf, *cuts, np.inf], labels=False).fillna(-1).astype(str)


def add_keys(frame):
    out = frame.copy()
    out["count"] = out["balls_before"].astype(str) + "_" + out["strikes_before"].astype(str)
    out["hands"] = out["pitcher_hand"].astype(str) + "_" + out["batter_hand"].astype(str)
    out["inning_bin"] = cut(out["inning"], [3, 6, 8])
    out["score_bin"] = cut(out["score_diff_pitcher_team"], [-3, -1, 0, 1, 3, 5])
    out["li_bin"] = cut(out["li"], [0.5, 0.8, 1.1, 1.5, 2.5])
    out["win_bin"] = cut(out["home_win_expectancy"], [0.2, 0.35, 0.5, 0.65, 0.8])
    out["pitcher_n_bin"] = cut(out["asof_pitcher_n"], [50, 150, 400, 1000, 2000, 4000])
    out["batter_n_bin"] = cut(out["asof_batter_n"], [30, 100, 300, 700, 1500])
    out["p_rate_bin"] = cut(out["asof_pitcher_success_rate"], [0.42, 0.45, 0.47, 0.49, 0.51, 0.54, 0.58])
    for window in (1, 3, 5):
        delta = pd.to_numeric(out[f"asof_pitcher_prev{window}_game_success_rate"], errors="coerce") - pd.to_numeric(out["asof_pitcher_success_rate"], errors="coerce")
        out[f"recent{window}_bin"] = cut(delta, [-0.06, -0.03, -0.01, 0.01, 0.03, 0.06])
    mix = out[["asof_pitcher_fastball_rate", "asof_pitcher_breaking_rate", "asof_pitcher_offspeed_rate"]].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy()
    out["mix"] = np.array(["fast", "break", "off"])[np.argmax(mix, axis=1)]
    steal = out["runner_on_1b"].eq(1) & out["runner_on_2b"].eq(0) & out["outs_before"].lt(2)
    out["steal_hand"] = np.where(steal, "steal_", "normal_") + out["pitcher_hand"].astype(str)
    out["pred20"] = cut(out["prediction"], list(0.30 + 0.025 * np.arange(17)))
    out["pred10"] = cut(out["prediction"], list(0.30 + 0.05 * np.arange(9)))
    return out


SPECS = {
    "gt_pred20": ["game_type", "pred20"],
    "gt_pred10_count": ["game_type", "pred10", "count"],
    "gt_pitcher": ["game_type", "pitcher_id"],
    "gt_pitcher_count": ["game_type", "pitcher_id", "count"],
    "gt_batter": ["game_type", "batter_id"],
    "gt_hands": ["game_type", "hands"],
    "gt_teams": ["game_type", "pitcher_team_id", "batter_team_id"],
    "gt_count": ["game_type", "count"],
    "gt_base_out": ["game_type", "base_state", "outs_before"],
    "gt_steal_hand": ["game_type", "steal_hand"],
    "gt_inning_li": ["game_type", "inning_bin", "li_bin"],
    "gt_score_li": ["game_type", "score_bin", "li_bin"],
    "gt_pitcher_n": ["game_type", "pitcher_n_bin"],
    "gt_p_rate": ["game_type", "p_rate_bin"],
    "gt_recent1": ["game_type", "recent1_bin"],
    "gt_recent3": ["game_type", "recent3_bin"],
    "gt_recent5": ["game_type", "recent5_bin"],
    "gt_mix": ["game_type", "mix"],
    "gt_mix_count": ["game_type", "mix", "count"],
    "gt_hands_steal": ["game_type", "hands", "steal_hand"],
}


def make_key(frame, columns):
    return frame[columns].astype(str).agg("|".join, axis=1)


def fold_group_correction(frame, key, shrink):
    correction = np.zeros(len(frame), np.float64)
    residual = frame["control_success"].to_numpy(np.float64) - frame["prediction"].to_numpy(np.float64)
    months = frame["game_month"].to_numpy()
    for train_months, val_months, _ in FOLDS:
        train_mask = np.isin(months, train_months)
        val_mask = np.isin(months, val_months)
        temp = pd.DataFrame({"key": key[train_mask].to_numpy(), "residual": residual[train_mask]})
        grouped = temp.groupby("key", observed=True)["residual"].agg(["sum", "count"])
        global_residual = temp["residual"].mean()
        values = (grouped["sum"] - grouped["count"] * global_residual) / (grouped["count"] + shrink)
        correction[val_mask] = key[val_mask].map(values).fillna(0.0).to_numpy()
    return correction


def segment_gains(frame, correction, scale):
    y = frame["control_success"].to_numpy(np.float64)
    p = frame["prediction"].to_numpy(np.float64)
    month = frame["game_month"].to_numpy()
    gains = []
    for _, val_months, _ in FOLDS:
        mask = np.isin(month, val_months)
        gains.append(score(y[mask], np.clip(p[mask] + scale * correction[mask], 1e-5, 1 - 1e-5)) - score(y[mask], p[mask]))
    mask = np.isin(month, ROLLING_MONTHS)
    overall = score(y[mask], np.clip(p[mask] + scale * correction[mask], 1e-5, 1 - 1e-5)) - score(y[mask], p[mask])
    return overall, gains


def group_search(frame):
    reports = []
    cache = {}
    for name, columns in SPECS.items():
        print(f"group {name}", flush=True)
        key = make_key(frame, columns)
        for shrink in (50.0, 150.0, 500.0, 1500.0):
            correction = fold_group_correction(frame, key, shrink)
            cache[(name, shrink)] = correction
            for scale in (0.25, 0.5, 0.75, 1.0):
                overall, gains = segment_gains(frame, correction, scale)
                reports.append({"name": name, "columns": "+".join(columns), "shrink": shrink, "scale": scale, "gain_all": overall, "gain_jun": gains[0], "gain_julaug": gains[1], "gain_late": gains[2], "min_gain": min(gains)})
    report = pd.DataFrame(reports).sort_values(["min_gain", "gain_all"], ascending=False)
    report.to_csv(ROOT / "v230_residual_single_report.csv", index=False)
    return report, cache


def r_signal_search(frame):
    y = frame["control_success"].to_numpy(float)
    base = frame["base"].to_numpy(float)
    r_signal = frame["r_signal"].fillna(0).to_numpy(float)
    month = frame["game_month"].to_numpy()
    gt = frame["game_type"].to_numpy()
    current = frame["prediction"].to_numpy(float)
    reports = []
    for scale_value in np.arange(0.20, 0.81, 0.05):
        candidate = current.copy()
        mask_r = gt == "R"
        candidate[mask_r] = sigmoid(logit(np.clip(base[mask_r], 0.02, 0.98)) + scale_value * r_signal[mask_r] + 0.008)
        gains = []
        for _, months, _ in FOLDS:
            mask = np.isin(month, months)
            gains.append(score(y[mask], candidate[mask]) - score(y[mask], current[mask]))
        mask = np.isin(month, ROLLING_MONTHS)
        reports.append({"r_scale": scale_value, "gain_all": score(y[mask], candidate[mask]) - score(y[mask], current[mask]), "gain_jun": gains[0], "gain_julaug": gains[1], "gain_late": gains[2], "min_gain": min(gains)})
    report = pd.DataFrame(reports).sort_values(["min_gain", "gain_all"], ascending=False)
    report.to_csv(ROOT / "v230_r_signal_scale_report.csv", index=False)
    return report


def ridge_design(frame):
    numeric_names = [
        "prediction", "inning", "balls_before", "strikes_before", "outs_before",
        "score_diff_pitcher_team", "num_runners_on", "home_win_expectancy",
        "away_win_expectancy", "li", "asof_pitcher_n", "asof_pitcher_success_rate",
        "asof_pitcher_reverse_rate", "asof_pitcher_middle_rate", "asof_pitcher_ball_rate",
        "asof_pitcher_strike_rate", "asof_pitcher_prev1_game_success_rate",
        "asof_pitcher_prev3_game_success_rate", "asof_pitcher_prev5_game_success_rate",
        "asof_pitcher_prev1_game_middle_rate", "asof_pitcher_prev3_game_middle_rate",
        "asof_pitcher_prev5_game_middle_rate", "asof_batter_n", "asof_batter_success_rate",
        "asof_batter_middle_rate", "asof_pitcher_pitchmix_n", "asof_pitcher_fastball_rate",
        "asof_pitcher_breaking_rate", "asof_pitcher_offspeed_rate",
    ]
    numeric = frame[numeric_names].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.fillna(numeric.median())
    p = np.clip(numeric["prediction"].to_numpy(float), 1e-5, 1 - 1e-5)
    numeric["pred_logit"] = logit(p)
    numeric["pred_center_sq"] = (p - 0.487) ** 2
    numeric["recent1_delta"] = numeric["asof_pitcher_prev1_game_success_rate"] - numeric["asof_pitcher_success_rate"]
    numeric["recent3_delta"] = numeric["asof_pitcher_prev3_game_success_rate"] - numeric["asof_pitcher_success_rate"]
    numeric["recent5_delta"] = numeric["asof_pitcher_prev5_game_success_rate"] - numeric["asof_pitcher_success_rate"]
    numeric["log_pitcher_n"] = np.log1p(numeric["asof_pitcher_n"].clip(lower=0))
    numeric["log_batter_n"] = np.log1p(numeric["asof_batter_n"].clip(lower=0))
    numeric["log_mix_n"] = np.log1p(numeric["asof_pitcher_pitchmix_n"].clip(lower=0))
    categorical = pd.DataFrame({
        "game_type": frame["game_type"].astype(str), "count": frame["count"].astype(str),
        "hands": frame["hands"].astype(str), "base_state": frame["base_state"].astype(str),
        "top_bottom": frame["top_bottom"].astype(str), "pitcher_team": frame["pitcher_team_id"].astype(str),
        "batter_team": frame["batter_team_id"].astype(str), "inning_bin": frame["inning_bin"].astype(str),
        "li_bin": frame["li_bin"].astype(str), "mix": frame["mix"].astype(str),
    })
    dummy = pd.get_dummies(categorical, prefix=categorical.columns, dtype=np.float64)
    return numeric.to_numpy(np.float64), numeric.columns.tolist(), dummy.to_numpy(np.float64), dummy.columns.tolist()


def fit_ridge(x_num, x_cat, y, train_mask, alpha):
    mean = x_num[train_mask].mean(axis=0)
    std = x_num[train_mask].std(axis=0)
    std[std < 1e-8] = 1.0
    num = np.clip((x_num - mean) / std, -8, 8)
    x = np.column_stack([np.ones(len(num)), num, x_cat])
    xt = x[train_mask]
    yt = y[train_mask]
    gram = xt.T @ xt / len(xt)
    rhs = xt.T @ yt / len(xt)
    penalty = np.eye(gram.shape[0]) * alpha
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(gram + penalty, rhs)
    return x @ coef


def ridge_search(frame):
    x_num, num_names, x_cat, cat_names = ridge_design(frame)
    target = frame["control_success"].to_numpy(float) - frame["prediction"].to_numpy(float)
    month = frame["game_month"].to_numpy()
    full_corrections = {}
    reports = []
    for alpha in (0.003, 0.01, 0.03, 0.10, 0.30, 1.0):
        correction = np.zeros(len(frame), float)
        for train_months, val_months, _ in FOLDS:
            train_mask = np.isin(month, train_months)
            val_mask = np.isin(month, val_months)
            # Preserve V230-R1's verified 2025 level shift.  The residual model
            # may learn only row-relative structure, not the fold-wide mean.
            centered_target = target - float(target[train_mask].mean())
            prediction = fit_ridge(x_num, x_cat, centered_target, train_mask, alpha)
            correction[val_mask] = prediction[val_mask]
        full_corrections[alpha] = correction
        for scale_value in (0.10, 0.20, 0.35, 0.50, 0.75, 1.0):
            overall, gains = segment_gains(frame, correction, scale_value)
            reports.append({"alpha": alpha, "scale": scale_value, "gain_all": overall, "gain_jun": gains[0], "gain_julaug": gains[1], "gain_late": gains[2], "min_gain": min(gains)})
    report = pd.DataFrame(reports).sort_values(["min_gain", "gain_all"], ascending=False)
    report.to_csv(ROOT / "v230_ridge_residual_report.csv", index=False)
    return report, full_corrections, (x_num, num_names, x_cat, cat_names)


def main():
    start = time.time()
    frame = add_keys(load_context(reconstruct()))
    print(f"rows={len(frame):,} r1_score={score(frame.control_success, frame.prediction):.6f}")
    group_report, _ = group_search(frame)
    print("\nStable group candidates:\n", group_report.head(12).to_string(index=False))
    r_report = r_signal_search(frame)
    print("\nR signal scale:\n", r_report.head(12).to_string(index=False))
    ridge_report, _, _ = ridge_search(frame)
    print("\nRidge residual:\n", ridge_report.head(12).to_string(index=False))
    summary = {
        "rows": len(frame), "r1_oof_score": score(frame.control_success, frame.prediction),
        "best_group": group_report.iloc[0].to_dict(),
        "best_r_signal": r_report.iloc[0].to_dict(),
        "best_ridge": ridge_report.iloc[0].to_dict(),
        "seconds": time.time() - start,
    }
    (ROOT / "v230_research_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
