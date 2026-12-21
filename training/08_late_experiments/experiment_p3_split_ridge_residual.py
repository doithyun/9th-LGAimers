from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data" / "train.csv"
CURRENT_PATH = ROOT / "v290_scalar_axis_oof.csv"
OUT_RESULTS = ROOT / "p3b_split_ridge_results.csv"
OUT_OOF = ROOT / "p3b_split_ridge_oof.csv"
OUT_REPORT = ROOT / "p3b_split_ridge_report.json"
OUT_MODELS = ROOT / "p3b_split_ridge_models"

ID = "row_id"
TARGET = "control_success"
CENTRE = float(np.log(0.487 / 0.513))
V230_SLOPE = 1.05
SHARP_ANCHOR_F = -0.062024620966811064
F_BETA = -0.18

ALPHAS = (300.0, 1000.0, 3000.0)
SCALES = (0.05, 0.10, 0.15, 0.20)

CATEGORICAL = [
    "top_bottom",
    "base_state",
    "pitcher_team_id",
    "batter_team_id",
    "game_dayofweek_cat",
    "inning_bucket",
    "count_state",
    "hand_matchup",
    "base_out_state",
    "pressure_bucket",
]

EXCLUDED_NUMERIC = {
    ID,
    TARGET,
    "season",
    "game_type",
    "pitcher_id",
    "batter_id",
    "pitcher_team_id",
    "batter_team_id",
    "top_bottom",
    "base_state",
    "game_month",
}


def logit(values: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(values, np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p) - np.log1p(-p)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def bss(y: np.ndarray, prediction: np.ndarray) -> float:
    y = np.asarray(y, np.float64)
    prediction = np.asarray(prediction, np.float64)
    reference = float(y.mean() * (1.0 - y.mean()))
    return float(
        100000.0
        * (1.0 - np.mean((prediction - y) ** 2) / reference)
    )


def p1_prediction(frame: pd.DataFrame) -> np.ndarray:
    current = frame["current"].to_numpy(np.float64)
    output = current.copy()
    f_mask = frame["game_type"].astype(str).eq("F").to_numpy()
    z = logit(current[f_mask])
    pre_v230_distance = (z - CENTRE) / V230_SLOPE
    sharp_feature = pre_v230_distance - SHARP_ANCHOR_F
    output[f_mask] = sigmoid(z + F_BETA * sharp_feature)
    return output


def load_2024() -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        TRAIN_PATH,
        encoding="utf-8-sig",
        chunksize=200_000,
        low_memory=False,
    ):
        keep = chunk["season"].eq(2024)
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
    frame = pd.concat(pieces, ignore_index=True)
    frame[ID] = frame[ID].astype(str)
    current = pd.read_csv(
        CURRENT_PATH,
        usecols=[ID, "current"],
        low_memory=False,
    )
    current[ID] = current[ID].astype(str)
    frame = frame.merge(current, on=ID, how="inner", validate="one_to_one")
    if len(frame) != 253_507:
        raise RuntimeError(f"Unexpected merged 2024 row count: {len(frame):,}")
    frame["p1_base"] = p1_prediction(frame)
    return frame


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    balls = pd.to_numeric(output["balls_before"], errors="coerce").fillna(0).astype(int)
    strikes = pd.to_numeric(output["strikes_before"], errors="coerce").fillna(0).astype(int)
    outs = pd.to_numeric(output["outs_before"], errors="coerce").fillna(0).astype(int)
    inning = pd.to_numeric(output["inning"], errors="coerce").fillna(0).astype(int)
    p_hand = output["pitcher_hand"].astype("string").fillna("NA")
    b_hand = output["batter_hand"].astype("string").fillna("NA")
    base_state = output["base_state"].astype("string").fillna("NA")
    li = pd.to_numeric(output["li"], errors="coerce").fillna(1.0)

    output["game_dayofweek_cat"] = output["game_dayofweek"].astype("string")
    output["inning_bucket"] = pd.cut(
        inning,
        [-np.inf, 3, 6, 8, np.inf],
        labels=["early", "middle", "late", "extra"],
    ).astype("string")
    output["count_state"] = balls.astype(str) + "-" + strikes.astype(str)
    output["hand_matchup"] = p_hand.astype(str) + "_" + b_hand.astype(str)
    output["base_out_state"] = base_state.astype(str) + "_o" + outs.astype(str)
    output["pressure_bucket"] = pd.cut(
        li,
        [-np.inf, 0.7, 1.5, 3.0, np.inf],
        labels=["low", "normal", "high", "extreme"],
    ).astype("string")

    p = np.clip(output["p1_base"].to_numpy(np.float64), 1e-6, 1.0 - 1e-6)
    output["base_logit"] = logit(p)
    output["base_uncertainty"] = p * (1.0 - p)
    output["base_distance"] = output["base_logit"] - CENTRE
    output["base_distance_sq"] = output["base_distance"] ** 2
    output["log_pitcher_n"] = np.log1p(
        pd.to_numeric(output["asof_pitcher_n"], errors="coerce").fillna(0).clip(lower=0)
    )
    output["log_batter_n"] = np.log1p(
        pd.to_numeric(output["asof_batter_n"], errors="coerce").fillna(0).clip(lower=0)
    )
    output["log_pitchmix_n"] = np.log1p(
        pd.to_numeric(output["asof_pitcher_pitchmix_n"], errors="coerce").fillna(0).clip(lower=0)
    )
    output["pitcher_recent_delta"] = (
        pd.to_numeric(output["asof_pitcher_prev5_game_success_rate"], errors="coerce")
        - pd.to_numeric(output["asof_pitcher_success_rate"], errors="coerce")
    )
    output["batter_pitcher_delta"] = (
        pd.to_numeric(output["asof_batter_success_rate"], errors="coerce")
        - pd.to_numeric(output["asof_pitcher_success_rate"], errors="coerce")
    )
    output["is_three_ball"] = balls.eq(3).astype(float)
    output["is_two_strike"] = strikes.eq(2).astype(float)
    output["is_full_count"] = (balls.eq(3) & strikes.eq(2)).astype(float)
    output["steal_pressure"] = (
        output["runner_on_1b"].eq(1)
        & output["runner_on_2b"].eq(0)
        & outs.lt(2)
    ).astype(float)
    return output


def feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [
        column
        for column in frame.columns
        if column not in EXCLUDED_NUMERIC
        and column not in CATEGORICAL
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    numeric = [column for column in numeric if column != "current"]
    return numeric, list(CATEGORICAL)


def make_pipeline(numeric: list[str], categorical: list[str], alpha: float) -> Pipeline:
    processor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=20,
                                sparse_output=True,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        sparse_threshold=0.3,
    )
    return Pipeline(
        [
            ("pre", processor),
            ("ridge", Ridge(alpha=float(alpha), solver="lsqr", tol=1e-6)),
        ]
    )


def evaluate_fold(
    frame: pd.DataFrame,
    train_index: np.ndarray,
    valid_index: np.ndarray,
    game_type: str,
    fold_name: str,
    numeric: list[str],
    categorical: list[str],
) -> tuple[list[dict], dict[tuple[float, float], np.ndarray]]:
    train = frame.iloc[train_index]
    valid = frame.iloc[valid_index]
    target_residual = (
        train[TARGET].to_numpy(np.float64)
        - train["p1_base"].to_numpy(np.float64)
    )
    y_valid = valid[TARGET].to_numpy(np.float64)
    base_valid = valid["p1_base"].to_numpy(np.float64)
    base_score = bss(y_valid, base_valid)
    rows: list[dict] = []
    predictions: dict[tuple[float, float], np.ndarray] = {}
    for alpha in ALPHAS:
        started = time.perf_counter()
        model = make_pipeline(numeric, categorical, alpha)
        model.fit(train, target_residual)
        # Remove the fitted global level using training rows only.  This keeps
        # the overlay focused on conditional error shape and prevents a month
        # shift in the validation/test period from becoming a global offset.
        train_correction_mean = float(
            np.asarray(model.predict(train), np.float64).mean()
        )
        correction = (
            np.asarray(model.predict(valid), np.float64)
            - train_correction_mean
        )
        correction = np.clip(correction, -0.05, 0.05)
        seconds = time.perf_counter() - started
        for scale in SCALES:
            candidate = np.clip(base_valid + scale * correction, 1e-5, 1 - 1e-5)
            candidate_score = bss(y_valid, candidate)
            rows.append(
                {
                    "game_type": game_type,
                    "fold": fold_name,
                    "train_rows": len(train),
                    "valid_rows": len(valid),
                    "alpha": alpha,
                    "scale": scale,
                    "base_bss": base_score,
                    "candidate_bss": candidate_score,
                    "gain": candidate_score - base_score,
                    "fit_seconds": seconds,
                    "correction_mean": float(correction.mean()),
                    "correction_std": float(correction.std()),
                    "train_correction_mean": train_correction_mean,
                }
            )
            predictions[(alpha, scale)] = candidate
    return rows, predictions


def main() -> None:
    print("Load official 2024 rows and exact P1 OOF base", flush=True)
    frame = add_features(load_2024())
    numeric, categorical = feature_columns(frame)
    print(
        f"rows={len(frame):,} numeric={len(numeric)} categorical={len(categorical)}",
        flush=True,
    )
    all_results: list[dict] = []
    group_oof: dict[tuple[str, float, float], np.ndarray] = {}

    for game_type in ("R", "F"):
        part = frame.loc[frame["game_type"].eq(game_type)].reset_index(drop=True)
        print(f"\n[{game_type}] rows={len(part):,}", flush=True)
        groups = part["pitcher_id"].astype(str).to_numpy()
        splitter = GroupKFold(n_splits=5)
        local_oof = {
            (alpha, scale): np.full(len(part), np.nan, np.float64)
            for alpha in ALPHAS
            for scale in SCALES
        }
        dummy = np.zeros((len(part), 1), np.float64)
        for fold, (train_index, valid_index) in enumerate(
            splitter.split(dummy, groups=groups), start=1
        ):
            print(f"[{game_type}] group fold {fold}/5", flush=True)
            rows, predictions = evaluate_fold(
                part,
                train_index,
                valid_index,
                game_type,
                f"group_{fold}",
                numeric,
                categorical,
            )
            all_results.extend(rows)
            for key, prediction in predictions.items():
                local_oof[key][valid_index] = prediction
            pd.DataFrame(all_results).to_csv(OUT_RESULTS, index=False)

        for key, prediction in local_oof.items():
            if not np.isfinite(prediction).all():
                raise RuntimeError(f"Incomplete OOF for {game_type} {key}")
            group_oof[(game_type, *key)] = prediction

        month = pd.to_numeric(part["game_month"], errors="coerce").fillna(0).to_numpy()
        time_folds = [
            ("time_to_june", month <= 5, month == 6),
            ("time_to_julaug", month <= 6, (month >= 7) & (month <= 8)),
            ("time_to_late", month <= 8, month >= 9),
        ]
        for fold_name, train_mask, valid_mask in time_folds:
            print(f"[{game_type}] {fold_name}", flush=True)
            rows, _ = evaluate_fold(
                part,
                np.flatnonzero(train_mask),
                np.flatnonzero(valid_mask),
                game_type,
                fold_name,
                numeric,
                categorical,
            )
            all_results.extend(rows)
            pd.DataFrame(all_results).to_csv(OUT_RESULTS, index=False)

    results = pd.DataFrame(all_results)
    summary_rows: list[dict] = []
    for game_type in ("R", "F"):
        part = frame.loc[frame["game_type"].eq(game_type)].reset_index(drop=True)
        y = part[TARGET].to_numpy(np.float64)
        base = part["p1_base"].to_numpy(np.float64)
        base_score = bss(y, base)
        subset = results.loc[results["game_type"].eq(game_type)]
        for alpha in ALPHAS:
            for scale in SCALES:
                candidate = group_oof[(game_type, alpha, scale)]
                group_gain = bss(y, candidate) - base_score
                selected = subset.loc[
                    subset["alpha"].eq(alpha) & subset["scale"].eq(scale)
                ]
                group_folds = selected.loc[selected["fold"].str.startswith("group_")]
                time_folds = selected.loc[selected["fold"].str.startswith("time_")]
                summary_rows.append(
                    {
                        "game_type": game_type,
                        "alpha": alpha,
                        "scale": scale,
                        "group_oof_gain": group_gain,
                        "group_min_gain": float(group_folds["gain"].min()),
                        "group_positive_folds": int((group_folds["gain"] > 0).sum()),
                        "time_mean_gain": float(time_folds["gain"].mean()),
                        "time_min_gain": float(time_folds["gain"].min()),
                        "time_positive_folds": int((time_folds["gain"] > 0).sum()),
                    }
                )
    summary = pd.DataFrame(summary_rows)
    accepted = summary.loc[
        (summary["group_oof_gain"] > 0)
        & (summary["group_min_gain"] >= 0)
        & (summary["time_min_gain"] >= 0)
    ].copy()
    summary.to_csv(ROOT / "p3b_split_ridge_summary.csv", index=False)

    output = frame[[ID, TARGET, "game_type", "pitcher_id", "game_month", "p1_base"]].copy()
    for game_type in ("R", "F"):
        mask = output["game_type"].eq(game_type).to_numpy()
        for alpha in ALPHAS:
            for scale in SCALES:
                label = f"{game_type}_a{int(alpha)}_s{int(scale * 100)}"
                values = np.full(len(output), np.nan, np.float64)
                values[mask] = group_oof[(game_type, alpha, scale)]
                output[label] = values
    output.to_csv(OUT_OOF, index=False)

    report = {
        "version": "p3_split_ridge_residual_1",
        "rows": len(frame),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "accepted": accepted.to_dict(orient="records"),
        "uses_test_data": False,
        "uses_other_test_rows": False,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSUMMARY", flush=True)
    print(
        summary.sort_values(
            ["game_type", "time_min_gain", "group_oof_gain"],
            ascending=[True, False, False],
        ).to_string(index=False),
        flush=True,
    )
    print("\nACCEPTED", flush=True)
    print(accepted.to_string(index=False), flush=True)

    if accepted.empty:
        print("No candidate passed both group and time validation; no final model saved.")
        return

    OUT_MODELS.mkdir(exist_ok=True)
    for game_type in ("R", "F"):
        candidates = accepted.loc[accepted["game_type"].eq(game_type)].copy()
        if candidates.empty:
            continue
        candidates["robust_score"] = (
            candidates["time_min_gain"]
            + 0.25 * candidates["group_oof_gain"]
        )
        best = candidates.sort_values("robust_score", ascending=False).iloc[0]
        part = frame.loc[frame["game_type"].eq(game_type)].copy()
        target_residual = (
            part[TARGET].to_numpy(np.float64)
            - part["p1_base"].to_numpy(np.float64)
        )
        model = make_pipeline(numeric, categorical, float(best["alpha"]))
        model.fit(part, target_residual)
        joblib.dump(
            {
                "model": model,
                "game_type": game_type,
                "scale": float(best["scale"]),
                "numeric": numeric,
                "categorical": categorical,
                "selection": best.to_dict(),
            },
            OUT_MODELS / f"p3_{game_type.lower()}_ridge.joblib",
            compress=3,
        )
        print(f"Saved final {game_type} model: {best.to_dict()}", flush=True)


if __name__ == "__main__":
    main()
