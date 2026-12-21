from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold

import experiment_v112_ablation as v112
import experiment_v117_r_specialist as v117


ROOT = Path(__file__).resolve().parent
CURRENT_PATH = ROOT / "v290_scalar_axis_oof.csv"
RESULT_PATH = ROOT / "p8_r_group_tuning_results.csv"
OOF_PATH = ROOT / "p8_r_group_tuning_oof.csv"
REPORT_PATH = ROOT / "p8_r_group_tuning_report.json"

ID = "row_id"
TARGET = "control_success"

SPECS = [
    {"name": "r_res_d2_l300", "depth": 2, "iterations": 140, "l2": 300.0, "learning_rate": 0.03, "seed": 8101},
    {"name": "r_res_d2_l600", "depth": 2, "iterations": 180, "l2": 600.0, "learning_rate": 0.025, "seed": 8102},
    {"name": "r_res_d3_l500", "depth": 3, "iterations": 120, "l2": 500.0, "learning_rate": 0.03, "seed": 8103},
    {"name": "r_res_d4_l800", "depth": 4, "iterations": 90, "l2": 800.0, "learning_rate": 0.03, "seed": 8104},
]
SCALES = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10)


def logit(values: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(values, np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p) - np.log1p(-p)


def bss(y: np.ndarray, prediction: np.ndarray) -> float:
    y = np.asarray(y, np.float64)
    prediction = np.asarray(prediction, np.float64)
    reference = float(y.mean() * (1.0 - y.mean()))
    return float(100000.0 * (1.0 - np.mean((prediction - y) ** 2) / reference))


def load_features() -> pd.DataFrame:
    rows = v117.load_r()
    state = v117.prior_state(rows, 2024)
    raw = rows.loc[rows["season"].eq(2024)].copy()
    features = v112.components.build_f_features(raw, state)
    current = pd.read_csv(CURRENT_PATH, usecols=[ID, "current"], low_memory=False)
    current[ID] = current[ID].astype(str)
    features[ID] = features[ID].astype(str)
    features = features.merge(current, on=ID, validate="one_to_one")
    features["p1_base"] = features["current"].to_numpy(np.float64)
    features["base_logit"] = logit(features["p1_base"].to_numpy(np.float64))
    features["base_uncertainty"] = (
        features["p1_base"].to_numpy(np.float64)
        * (1.0 - features["p1_base"].to_numpy(np.float64))
    )
    features["base_distance_sq"] = features["base_logit"] ** 2
    features["pitcher_recent_delta"] = (
        pd.to_numeric(features["asof_pitcher_prev5_game_success_rate"], errors="coerce")
        - pd.to_numeric(features["asof_pitcher_success_rate"], errors="coerce")
    )
    return features.reset_index(drop=True)


def matrix(features: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    layout = dict(v112.F_SPEC)
    layout["use_ids"] = False
    output, categorical = v112.components.model_matrix(features, layout)
    output["p1_base"] = features["p1_base"].to_numpy(np.float64)
    output["base_logit"] = features["base_logit"].to_numpy(np.float64)
    output["base_uncertainty"] = features["base_uncertainty"].to_numpy(np.float64)
    output["base_distance_sq"] = features["base_distance_sq"].to_numpy(np.float64)
    output["pitcher_recent_delta"] = features["pitcher_recent_delta"].to_numpy(np.float64)
    return output, categorical


def make_model(spec: dict) -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function="RMSE",
        iterations=int(spec["iterations"]),
        depth=int(spec["depth"]),
        learning_rate=float(spec["learning_rate"]),
        l2_leaf_reg=float(spec["l2"]),
        random_strength=1.0,
        random_seed=int(spec["seed"]),
        allow_writing_files=False,
        verbose=False,
        thread_count=6,
        task_type="CPU",
    )


def fit_correction(
    spec: dict,
    x: pd.DataFrame,
    categorical: list[str],
    features: pd.DataFrame,
    train_index: np.ndarray,
    valid_index: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    y_train = features.iloc[train_index][TARGET].to_numpy(np.float64)
    base_train = features.iloc[train_index]["p1_base"].to_numpy(np.float64)
    model = make_model(spec)
    started = time.perf_counter()
    model.fit(
        x.iloc[train_index],
        y_train - base_train,
        cat_features=categorical,
    )
    # Frozen train-only centre keeps the residual expert from moving the
    # population level when the target month or test season shifts.
    train_mean = float(
        np.asarray(model.predict(x.iloc[train_index], thread_count=6), np.float64).mean()
    )
    correction = (
        np.asarray(model.predict(x.iloc[valid_index], thread_count=6), np.float64)
        - train_mean
    )
    correction = np.clip(correction, -0.05, 0.05)
    return correction, train_mean, time.perf_counter() - started


def evaluate_predictions(
    features: pd.DataFrame,
    correction: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    fold_kind: str,
    spec_name: str,
) -> list[dict]:
    y = features[TARGET].to_numpy(np.float64)
    base = features["p1_base"].to_numpy(np.float64)
    records: list[dict] = []
    for scale in SCALES:
        prediction = np.clip(base + scale * correction, 1e-5, 1.0 - 1e-5)
        gains = [
            bss(y[valid], prediction[valid]) - bss(y[valid], base[valid])
            for _, valid in splits
        ]
        records.append(
            {
                "candidate": spec_name,
                "fold_kind": fold_kind,
                "scale": scale,
                "gain": bss(y, prediction) - bss(y, base),
                "fold_min_gain": min(gains),
                "fold_mean_gain": float(np.mean(gains)),
                "positive_folds": int(sum(value > 0 for value in gains)),
                "fold_gains": json.dumps(gains),
                "correction_mean": float(correction.mean()),
                "correction_std": float(correction.std()),
            }
        )
    return records


def main() -> None:
    features = load_features()
    x, categorical = matrix(features)
    y = features[TARGET].to_numpy(np.float64)
    base = features["p1_base"].to_numpy(np.float64)
    groups = features["pitcher_id"].astype(str).to_numpy()
    group_splits = list(
        GroupKFold(n_splits=3).split(np.zeros((len(features), 1)), groups=groups)
    )
    print(
        f"2024 R rows={len(features):,} pitchers={pd.Series(groups).nunique()} "
        f"P1_BSS={bss(y, base):.6f}",
        flush=True,
    )

    all_records: list[dict] = []
    group_corrections: dict[str, np.ndarray] = {}
    group_fit: dict[str, dict] = {}
    for spec in SPECS:
        print(f"\nGROUP {spec['name']}", flush=True)
        correction = np.full(len(features), np.nan, np.float64)
        centres: list[float] = []
        seconds: list[float] = []
        for fold, (train_index, valid_index) in enumerate(group_splits, start=1):
            values, centre, elapsed = fit_correction(
                spec, x, categorical, features, train_index, valid_index
            )
            correction[valid_index] = values
            centres.append(centre)
            seconds.append(elapsed)
            print(f"  fold {fold}/3", flush=True)
        if not np.isfinite(correction).all():
            raise RuntimeError(f"Incomplete group OOF for {spec['name']}")
        group_corrections[spec["name"]] = correction
        group_fit[spec["name"]] = {
            "centres": centres,
            "fit_seconds": seconds,
        }
        all_records.extend(
            evaluate_predictions(
                features, correction, group_splits, "pitcher_group", spec["name"]
            )
        )
        pd.DataFrame(all_records).to_csv(RESULT_PATH, index=False)

    group_result = pd.DataFrame(all_records)
    ranked = group_result.sort_values(
        ["fold_min_gain", "gain"], ascending=False
    )
    finalist_names = list(dict.fromkeys(ranked["candidate"].tolist()))[:2]
    print(f"\nTIME finalists={finalist_names}", flush=True)

    month = pd.to_numeric(features["game_month"], errors="coerce").fillna(0).to_numpy()
    time_splits = [
        (np.flatnonzero(month <= 5), np.flatnonzero(month == 6)),
        (np.flatnonzero(month <= 6), np.flatnonzero((month >= 7) & (month <= 8))),
        (np.flatnonzero(month <= 8), np.flatnonzero(month >= 9)),
    ]
    spec_map = {spec["name"]: spec for spec in SPECS}
    time_corrections: dict[str, np.ndarray] = {}
    time_fit: dict[str, dict] = {}
    for name in finalist_names:
        print(f"\nTIME {name}", flush=True)
        spec = spec_map[name]
        correction = np.full(len(features), np.nan, np.float64)
        centres: list[float] = []
        seconds: list[float] = []
        for fold, (train_index, valid_index) in enumerate(time_splits, start=1):
            values, centre, elapsed = fit_correction(
                spec, x, categorical, features, train_index, valid_index
            )
            correction[valid_index] = values
            centres.append(centre)
            seconds.append(elapsed)
            print(f"  fold {fold}/3", flush=True)
        # Only validation months are populated; evaluate each time fold directly.
        records = []
        for scale in SCALES:
            gains = []
            for _, valid_index in time_splits:
                pred = np.clip(
                    base[valid_index] + scale * correction[valid_index],
                    1e-5,
                    1.0 - 1e-5,
                )
                gains.append(
                    bss(y[valid_index], pred) - bss(y[valid_index], base[valid_index])
                )
            records.append(
                {
                    "candidate": name,
                    "fold_kind": "month_forward",
                    "scale": scale,
                    "gain": float(np.mean(gains)),
                    "fold_min_gain": min(gains),
                    "fold_mean_gain": float(np.mean(gains)),
                    "positive_folds": int(sum(value > 0 for value in gains)),
                    "fold_gains": json.dumps(gains),
                    "correction_mean": float(np.nanmean(correction)),
                    "correction_std": float(np.nanstd(correction)),
                }
            )
        all_records.extend(records)
        time_corrections[name] = correction
        time_fit[name] = {"centres": centres, "fit_seconds": seconds}
        pd.DataFrame(all_records).to_csv(RESULT_PATH, index=False)

    result = pd.DataFrame(all_records)
    group_rows = result.loc[result["fold_kind"].eq("pitcher_group")]
    time_rows = result.loc[result["fold_kind"].eq("month_forward")]
    combined = group_rows.merge(
        time_rows,
        on=["candidate", "scale"],
        suffixes=("_group", "_time"),
    )
    accepted = combined.loc[
        (combined["gain_group"] > 0)
        & (combined["fold_min_gain_group"] >= 0)
        & (combined["gain_time"] > 0)
        & (combined["fold_min_gain_time"] >= 0)
    ].copy()
    combined.to_csv(ROOT / "p8_r_group_tuning_combined.csv", index=False)

    output = features[[ID, TARGET, "pitcher_id", "game_month", "p1_base"]].copy()
    for name, correction in group_corrections.items():
        output[f"{name}_correction"] = correction
    output.to_csv(OOF_PATH, index=False)
    REPORT_PATH.write_text(
        json.dumps(
            {
                "version": "p8_r_group_tuning_1",
                "specs": SPECS,
                "group_fit": group_fit,
                "time_fit": time_fit,
                "accepted": accepted.to_dict(orient="records"),
                "uses_test_data": False,
                "uses_other_test_rows": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nGROUP TOP", flush=True)
    print(group_rows.sort_values(["fold_min_gain", "gain"], ascending=False).head(25).to_string(index=False), flush=True)
    print("\nCOMBINED", flush=True)
    print(combined.sort_values(["fold_min_gain_time", "gain_group"], ascending=False).to_string(index=False), flush=True)
    print("\nACCEPTED", flush=True)
    print(accepted.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
