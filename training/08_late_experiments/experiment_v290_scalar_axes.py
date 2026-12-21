from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

import experiment_v111_f_reliability_gate as source


ROOT = Path(__file__).resolve().parent
V85_PATH = (
    ROOT
    / "baseball_v290_training_bundle"
    / "derived_training_data"
    / "v85_validation_predictions.csv"
)
RESULT_PATH = ROOT / "v290_scalar_axis_results.csv"
PARAM_PATH = ROOT / "v290_scalar_axis_parameters.json"
OOF_PATH = ROOT / "v290_scalar_axis_oof.csv"

CENTRE = float(np.log(0.487 / 0.513))
CURRENT = {
    "f_weight": 0.60,
    "noid_early": 0.75,
    "noid_mid": 0.50,
    "noid_late": 0.0,
    "f_slope": 1.05,
    "f_shift": 0.0,
    "r_scale": 0.45,
    "r_slope": 1.05,
    "r_shift": 0.008,
    "v80_weight": 0.40,
}


def logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped) - np.log1p(-clipped)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def brier_skill(y: np.ndarray, prediction: np.ndarray) -> float:
    y = np.asarray(y, np.float64)
    prediction = np.asarray(prediction, np.float64)
    rate = float(y.mean())
    return float(
        100000.0
        * (1.0 - np.mean((prediction - y) ** 2) / (rate * (1.0 - rate)))
    )


def f_prediction(frame: pd.DataFrame, profile: str, parameters: np.ndarray) -> np.ndarray:
    if profile == "calibration":
        weight = CURRENT["f_weight"]
        early, mid, late = (
            CURRENT["noid_early"], CURRENT["noid_mid"], CURRENT["noid_late"]
        )
        slope, shift = parameters
    elif profile == "mixture":
        weight, early, mid, late = parameters
        slope, shift = CURRENT["f_slope"], CURRENT["f_shift"]
    elif profile == "weight_calibration":
        weight, slope, shift = parameters
        early, mid, late = (
            CURRENT["noid_early"], CURRENT["noid_mid"], CURRENT["noid_late"]
        )
    elif profile == "joint":
        weight, early, mid, late, slope, shift = parameters
    else:
        raise ValueError(profile)

    month = frame["game_month"].to_numpy(np.float64)
    gate = np.where(month <= 6, early, np.where(month <= 8, mid, late))
    id_expert = frame["id_expert"].to_numpy(np.float64)
    noid_expert = frame["noid_expert"].to_numpy(np.float64)
    expert = (1.0 - gate) * id_expert + gate * noid_expert
    base = frame["base"].to_numpy(np.float64)
    mixed = np.clip(base + weight * (expert - base), 0.01, 0.99)
    return sigmoid(CENTRE + slope * (logit(mixed) - CENTRE) + shift)


def r_prediction(frame: pd.DataFrame, profile: str, parameters: np.ndarray) -> np.ndarray:
    if profile == "v95":
        scale = float(parameters[0])
        slope, shift = CURRENT["r_slope"], CURRENT["r_shift"]
    elif profile == "calibration":
        scale = CURRENT["r_scale"]
        slope, shift = parameters
    elif profile == "joint":
        scale, slope, shift = parameters
    else:
        raise ValueError(profile)
    base_logit = logit(frame["base"].to_numpy(np.float64))
    v95_logit = base_logit + scale * frame["r_signal"].to_numpy(np.float64)
    return sigmoid(CENTRE + slope * (v95_logit - CENTRE) + shift)


def group_cv(
    frame: pd.DataFrame,
    groups: pd.Series,
    predictor,
    profile: str,
    initial: list[float],
    bounds: list[tuple[float, float]],
) -> tuple[np.ndarray, list[list[float]], np.ndarray]:
    y = frame[source.TARGET].to_numpy(np.float64)
    oof = np.full(len(frame), np.nan, dtype=np.float64)
    fold_parameters: list[list[float]] = []
    splitter = GroupKFold(n_splits=5)
    dummy = np.zeros((len(frame), 1), dtype=np.float64)
    for train_index, validation_index in splitter.split(
        dummy, groups=groups.astype(str).to_numpy()
    ):
        train = frame.iloc[train_index]
        validation = frame.iloc[validation_index]
        y_train = y[train_index]

        def objective(values: np.ndarray) -> float:
            prediction = predictor(train, profile, values)
            return float(np.mean((prediction - y_train) ** 2))

        fitted = minimize(
            objective,
            np.asarray(initial, np.float64),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-14},
        )
        if not fitted.success:
            raise RuntimeError(f"{profile} fold optimization failed: {fitted.message}")
        values = np.asarray(fitted.x, np.float64)
        fold_parameters.append(values.tolist())
        oof[validation_index] = predictor(validation, profile, values)
    if not np.isfinite(oof).all():
        raise RuntimeError(f"Incomplete OOF for {profile}")

    def final_objective(values: np.ndarray) -> float:
        return float(np.mean((predictor(frame, profile, values) - y) ** 2))

    final_fit = minimize(
        final_objective,
        np.asarray(initial, np.float64),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 1000, "ftol": 1e-14},
    )
    if not final_fit.success:
        raise RuntimeError(f"{profile} final optimization failed: {final_fit.message}")
    return oof, fold_parameters, np.asarray(final_fit.x, np.float64)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    component, f_frame = source.load_frame()
    component[source.ID] = component[source.ID].astype(str)
    official = pd.read_csv(
        source.TRAIN_PATH,
        usecols=[
            source.ID, "season", "game_type", "pitcher_id", "batter_id"
        ],
        encoding="utf-8-sig",
        low_memory=False,
    )
    official[source.ID] = official[source.ID].astype(str)
    official = official.loc[official["season"].eq(2024)].copy()

    f_frame["id_expert"] = (
        0.5 * f_frame["seed_91"].to_numpy(np.float64)
        + 0.5 * f_frame["seed_2026"].to_numpy(np.float64)
    )
    f_frame["noid_expert"] = (
        0.5 * f_frame["reg_d4_noids_s2026"].to_numpy(np.float64)
        + 0.5 * f_frame["noids_d5"].to_numpy(np.float64)
    )

    r_frame = (
        component.loc[component["game_type"].eq("R"), [
            source.ID, source.TARGET, "base", "r_signal", "game_month"
        ]]
        .merge(
            official.loc[official["game_type"].eq("R"), [
                source.ID, "pitcher_id", "batter_id"
            ]],
            on=source.ID,
            validate="one_to_one",
        )
    )
    f_groups = f_frame[[source.ID]].merge(
        official.loc[official["game_type"].eq("F"), [source.ID, "pitcher_id"]],
        on=source.ID,
        validate="one_to_one",
    )["pitcher_id"]

    v85 = pd.read_csv(V85_PATH, low_memory=False)
    v85[source.ID] = v85[source.ID].astype(str)
    v85 = component[[source.ID]].merge(v85, on=source.ID, validate="one_to_one")
    delta80 = (
        v85["v85_w40_symmetric"].to_numpy(np.float64)
        - v85["v85_w25_symmetric"].to_numpy(np.float64)
    ) / 0.15
    intercept80 = v85["v85_w25_symmetric"].to_numpy(np.float64) - 0.25 * delta80
    component["v80_intercept"] = intercept80
    component["v80_delta"] = delta80
    max_difference = float(
        np.max(
            np.abs(
                component["base"].to_numpy(np.float64)
                - (intercept80 + 0.40 * delta80)
            )
        )
    )
    if max_difference > 1e-10:
        raise RuntimeError(f"V80 reconstruction mismatch: {max_difference}")
    component = component.merge(
        official[[source.ID, "pitcher_id"]], on=source.ID, validate="one_to_one"
    )
    return component, f_frame, r_frame, f_groups


def combine(component: pd.DataFrame, r_values: np.ndarray, f_values: np.ndarray) -> np.ndarray:
    output = np.empty(len(component), dtype=np.float64)
    r_mask = component["game_type"].eq("R").to_numpy()
    f_mask = component["game_type"].eq("F").to_numpy()
    output[r_mask] = r_values
    output[f_mask] = f_values
    return output


def current_predictions(
    f_frame: pd.DataFrame, r_frame: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    f_current = f_prediction(
        f_frame,
        "joint",
        np.asarray([
            CURRENT["f_weight"], CURRENT["noid_early"], CURRENT["noid_mid"],
            CURRENT["noid_late"], CURRENT["f_slope"], CURRENT["f_shift"]
        ]),
    )
    r_current = r_prediction(
        r_frame,
        "joint",
        np.asarray([CURRENT["r_scale"], CURRENT["r_slope"], CURRENT["r_shift"]]),
    )
    return f_current, r_current


def segment_bss(frame: pd.DataFrame, prediction: np.ndarray) -> dict[str, float]:
    month = frame["game_month"].to_numpy(np.float64)
    y = frame[source.TARGET].to_numpy(np.float64)
    return {
        "early": brier_skill(y[month <= 6], prediction[month <= 6]),
        "mid": brier_skill(
            y[(month >= 7) & (month <= 8)], prediction[(month >= 7) & (month <= 8)]
        ),
        "late": brier_skill(y[month >= 9], prediction[month >= 9]),
    }


def v80_prediction(
    component: pd.DataFrame,
    f_frame: pd.DataFrame,
    weight: float,
) -> np.ndarray:
    candidate_base = (
        component["v80_intercept"].to_numpy(np.float64)
        + float(weight) * component["v80_delta"].to_numpy(np.float64)
    )
    r_mask = component["game_type"].eq("R").to_numpy()
    f_mask = component["game_type"].eq("F").to_numpy()
    output = np.empty(len(component), dtype=np.float64)

    r_logit = logit(candidate_base[r_mask]) + CURRENT["r_scale"] * component.loc[
        r_mask, "r_signal"
    ].fillna(0.0).to_numpy(np.float64)
    output[r_mask] = sigmoid(
        CENTRE + CURRENT["r_slope"] * (r_logit - CENTRE) + CURRENT["r_shift"]
    )

    month = f_frame["game_month"].to_numpy(np.float64)
    gate = np.where(
        month <= 6,
        CURRENT["noid_early"],
        np.where(month <= 8, CURRENT["noid_mid"], CURRENT["noid_late"]),
    )
    expert = (
        (1.0 - gate) * f_frame["id_expert"].to_numpy(np.float64)
        + gate * f_frame["noid_expert"].to_numpy(np.float64)
    )
    mixed = np.clip(
        candidate_base[f_mask]
        + CURRENT["f_weight"] * (expert - candidate_base[f_mask]),
        0.01,
        0.99,
    )
    output[f_mask] = sigmoid(
        CENTRE + CURRENT["f_slope"] * (logit(mixed) - CENTRE) + CURRENT["f_shift"]
    )
    return output


def v80_group_cv(
    component: pd.DataFrame,
    f_frame: pd.DataFrame,
) -> tuple[np.ndarray, list[float], float]:
    y = component[source.TARGET].to_numpy(np.float64)
    groups = component["pitcher_id"].astype(str).to_numpy()
    splitter = GroupKFold(n_splits=5)
    oof = np.full(len(component), np.nan, np.float64)
    weights: list[float] = []
    dummy = np.zeros((len(component), 1), np.float64)
    grid = np.arange(0.20, 0.601, 0.01)
    all_predictions = {
        float(weight): v80_prediction(component, f_frame, float(weight))
        for weight in grid
    }
    for train_index, validation_index in splitter.split(dummy, groups=groups):
        losses = [
            float(np.mean((all_predictions[float(weight)][train_index] - y[train_index]) ** 2))
            for weight in grid
        ]
        weight = float(grid[int(np.argmin(losses))])
        weights.append(weight)
        oof[validation_index] = all_predictions[weight][validation_index]
    full_losses = [
        float(np.mean((all_predictions[float(weight)] - y) ** 2)) for weight in grid
    ]
    final_weight = float(grid[int(np.argmin(full_losses))])
    return oof, weights, final_weight


def main() -> None:
    print("Load and reconstruct V290 OOF", flush=True)
    component, f_frame, r_frame, f_groups = load()
    target = component[source.TARGET].to_numpy(np.float64)
    f_current, r_current = current_predictions(f_frame, r_frame)
    current_full = combine(component, r_current, f_current)
    current_score = brier_skill(target, current_full)
    results = [{
        "axis": "current",
        "full_bss": current_score,
        "gain": 0.0,
        "group_bss": np.nan,
        "early_bss": np.nan,
        "mid_bss": np.nan,
        "late_bss": np.nan,
    }]
    parameters: dict[str, dict] = {}
    oof_output = component[[source.ID, source.TARGET, "game_type"]].copy()
    oof_output["current"] = current_full

    f_profiles = {
        "f_calibration": (
            "calibration", [CURRENT["f_slope"], CURRENT["f_shift"]],
            [(0.80, 1.30), (-0.05, 0.05)],
        ),
        "f_mixture": (
            "mixture", [CURRENT["f_weight"], CURRENT["noid_early"],
                        CURRENT["noid_mid"], CURRENT["noid_late"]],
            [(0.25, 0.75), (0.40, 0.95), (0.20, 0.80), (0.0, 0.40)],
        ),
        "f_weight_calibration": (
            "weight_calibration", [CURRENT["f_weight"], CURRENT["f_slope"],
                                   CURRENT["f_shift"]],
            [(0.25, 0.75), (0.80, 1.30), (-0.05, 0.05)],
        ),
        "f_joint": (
            "joint", [CURRENT["f_weight"], CURRENT["noid_early"],
                      CURRENT["noid_mid"], CURRENT["noid_late"],
                      CURRENT["f_slope"], CURRENT["f_shift"]],
            [(0.25, 0.75), (0.40, 0.95), (0.20, 0.80), (0.0, 0.40),
             (0.80, 1.30), (-0.05, 0.05)],
        ),
    }
    f_oofs: dict[str, np.ndarray] = {}
    for label, (profile, initial, bounds) in f_profiles.items():
        print(f"Fit {label}", flush=True)
        oof, folds, final = group_cv(
            f_frame, f_groups, f_prediction, profile, initial, bounds
        )
        f_oofs[label] = oof
        full = combine(component, r_current, oof)
        segments = segment_bss(f_frame, oof)
        score = brier_skill(target, full)
        results.append({
            "axis": label,
            "full_bss": score,
            "gain": score - current_score,
            "group_bss": brier_skill(
                f_frame[source.TARGET].to_numpy(np.float64), oof
            ),
            "early_bss": segments["early"],
            "mid_bss": segments["mid"],
            "late_bss": segments["late"],
        })
        parameters[label] = {"folds": folds, "final": final.tolist()}
        oof_output[label] = full

    r_groups = r_frame["pitcher_id"]
    r_profiles = {
        "r_v95": (
            "v95", [CURRENT["r_scale"]], [(0.0, 1.30)],
        ),
        "r_calibration": (
            "calibration", [CURRENT["r_slope"], CURRENT["r_shift"]],
            [(0.80, 1.30), (-0.03, 0.03)],
        ),
        "r_joint": (
            "joint", [CURRENT["r_scale"], CURRENT["r_slope"], CURRENT["r_shift"]],
            [(0.0, 1.30), (0.80, 1.30), (-0.03, 0.03)],
        ),
    }
    r_oofs: dict[str, np.ndarray] = {}
    for label, (profile, initial, bounds) in r_profiles.items():
        print(f"Fit {label}", flush=True)
        oof, folds, final = group_cv(
            r_frame, r_groups, r_prediction, profile, initial, bounds
        )
        r_oofs[label] = oof
        full = combine(component, oof, f_current)
        segments = segment_bss(r_frame, oof)
        score = brier_skill(target, full)
        results.append({
            "axis": label,
            "full_bss": score,
            "gain": score - current_score,
            "group_bss": brier_skill(
                r_frame[source.TARGET].to_numpy(np.float64), oof
            ),
            "early_bss": segments["early"],
            "mid_bss": segments["mid"],
            "late_bss": segments["late"],
        })
        parameters[label] = {"folds": folds, "final": final.tolist()}
        oof_output[label] = full

    print("Fit V80 blend weight", flush=True)
    v80_oof, v80_folds, v80_final = v80_group_cv(component, f_frame)
    v80_score = brier_skill(target, v80_oof)
    results.append({
        "axis": "v80_weight",
        "full_bss": v80_score,
        "gain": v80_score - current_score,
        "group_bss": np.nan,
        "early_bss": np.nan,
        "mid_bss": np.nan,
        "late_bss": np.nan,
    })
    parameters["v80_weight"] = {"folds": v80_folds, "final": v80_final}
    oof_output["v80_weight"] = v80_oof

    best_f = max(f_oofs, key=lambda key: brier_skill(
        target, combine(component, r_current, f_oofs[key])
    ))
    best_r = max(r_oofs, key=lambda key: brier_skill(
        target, combine(component, r_oofs[key], f_current)
    ))
    combined = combine(component, r_oofs[best_r], f_oofs[best_f])
    combined_score = brier_skill(target, combined)
    results.append({
        "axis": f"combined_{best_r}_{best_f}",
        "full_bss": combined_score,
        "gain": combined_score - current_score,
        "group_bss": np.nan,
        "early_bss": np.nan,
        "mid_bss": np.nan,
        "late_bss": np.nan,
    })
    parameters["best_combined"] = {"f": best_f, "r": best_r}
    oof_output["best_combined"] = combined

    result = pd.DataFrame(results).sort_values("full_bss", ascending=False)
    result.to_csv(RESULT_PATH, index=False)
    PARAM_PATH.write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    oof_output.to_csv(OOF_PATH, index=False)
    print("\nRESULT", flush=True)
    print(result.to_string(index=False), flush=True)
    print("\nPARAMETERS", flush=True)
    print(json.dumps(parameters, indent=2), flush=True)
    print(f"\nSaved {RESULT_PATH}", flush=True)
    print(f"Saved {PARAM_PATH}", flush=True)
    print(f"Saved {OOF_PATH}", flush=True)


if __name__ == "__main__":
    main()
