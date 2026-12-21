from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

import experiment_v111_f_reliability_gate as source


ROOT = Path(__file__).resolve().parent
CURRENT_PATH = ROOT / "v290_scalar_axis_oof.csv"
RESULT_PATH = ROOT / "p1_adaptive_f_results.csv"
OOF_PATH = ROOT / "p1_adaptive_f_oof.csv"
PARAM_PATH = ROOT / "p1_adaptive_f_parameters.json"

CENTRE = float(np.log(0.487 / 0.513))
BASE_BETA = -0.18
SHARP_ANCHOR_F = -0.062024620966811064
BETA_LOW = -0.28
BETA_HIGH = 0.0
LAMBDAS = (0.0, 1e-4, 5e-4, 1e-3, 5e-3)


def logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(values) - np.log1p(-values)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def bss(y: np.ndarray, prediction: np.ndarray) -> float:
    y = np.asarray(y, np.float64)
    prediction = np.asarray(prediction, np.float64)
    reference = float(y.mean() * (1.0 - y.mean()))
    return float(100000.0 * (1.0 - np.mean((prediction - y) ** 2) / reference))


def load_frame() -> pd.DataFrame:
    _, frame = source.load_frame()
    current = pd.read_csv(
        CURRENT_PATH,
        usecols=[source.ID, "current"],
        low_memory=False,
    )
    current[source.ID] = current[source.ID].astype(str)
    frame = frame.merge(current, on=source.ID, validate="one_to_one")

    component_columns = [
        "base",
        "seed_91",
        "seed_2026",
        "reg_d4_noids_s2026",
        "noids_d5",
    ]
    component_logits = np.column_stack(
        [logit(frame[column].to_numpy(np.float64)) for column in component_columns]
    )
    frame["model_disagreement"] = np.std(component_logits, axis=1)
    frame["log_pitcher_n"] = np.log1p(
        pd.to_numeric(frame["asof_pitcher_n"], errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0)
        .to_numpy(np.float64)
    )
    final_logit = logit(frame["current"].to_numpy(np.float64))
    pre_v230_distance = (final_logit - CENTRE) / 1.05
    frame["sharp_feature"] = pre_v230_distance - SHARP_ANCHOR_F
    pre_v230_probability = sigmoid(CENTRE + pre_v230_distance)
    frame["tailness"] = 1.0 - 4.0 * pre_v230_probability * (
        1.0 - pre_v230_probability
    )
    return frame


class Design:
    def __init__(self, columns: list[str]):
        self.columns = list(columns)
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}

    def fit(self, frame: pd.DataFrame) -> "Design":
        for column in self.columns:
            values = frame[column].to_numpy(np.float64)
            self.means[column] = float(values.mean())
            self.stds[column] = max(float(values.std()), 1e-8)
        return self

    def matrix(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.columns:
            return np.empty((len(frame), 0), np.float64)
        return np.column_stack(
            [
                (frame[column].to_numpy(np.float64) - self.means[column])
                / self.stds[column]
                for column in self.columns
            ]
        )

    def state(self) -> dict:
        return {
            "columns": self.columns,
            "means": self.means,
            "stds": self.stds,
        }


def predict(
    frame: pd.DataFrame,
    design: Design,
    gamma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    adjustment = design.matrix(frame) @ np.asarray(gamma, np.float64)
    beta = np.clip(BASE_BETA + adjustment, BETA_LOW, BETA_HIGH)
    output_logit = (
        logit(frame["current"].to_numpy(np.float64))
        + beta * frame["sharp_feature"].to_numpy(np.float64)
    )
    return sigmoid(output_logit), beta


def fit_gamma(
    frame: pd.DataFrame,
    design: Design,
    penalty: float,
) -> np.ndarray:
    y = frame[source.TARGET].to_numpy(np.float64)
    width = len(design.columns)
    if width == 0:
        return np.empty(0, np.float64)

    def objective(gamma: np.ndarray) -> float:
        prediction, _ = predict(frame, design, gamma)
        return float(
            np.mean((prediction - y) ** 2)
            + float(penalty) * np.sum(np.asarray(gamma, np.float64) ** 2)
        )

    fitted = minimize(
        objective,
        np.zeros(width, np.float64),
        method="L-BFGS-B",
        bounds=[(-0.15, 0.15)] * width,
        options={"maxiter": 500, "ftol": 1e-15},
    )
    if not fitted.success:
        raise RuntimeError(f"Adaptive F fit failed: {fitted.message}")
    return np.asarray(fitted.x, np.float64)


def choose_penalty(frame: pd.DataFrame, columns: list[str]) -> float:
    groups = frame["pitcher_id"].astype(str).to_numpy()
    splits = min(4, max(2, int(pd.Series(groups).nunique())))
    splitter = GroupKFold(n_splits=splits)
    losses = {value: [] for value in LAMBDAS}
    dummy = np.zeros((len(frame), 1), np.float64)
    for train_index, validation_index in splitter.split(dummy, groups=groups):
        train = frame.iloc[train_index]
        validation = frame.iloc[validation_index]
        design = Design(columns).fit(train)
        y_validation = validation[source.TARGET].to_numpy(np.float64)
        for penalty in LAMBDAS:
            gamma = fit_gamma(train, design, penalty)
            prediction, _ = predict(validation, design, gamma)
            losses[penalty].append(float(np.mean((prediction - y_validation) ** 2)))
    return min(LAMBDAS, key=lambda value: float(np.mean(losses[value])))


def nested_oof(
    frame: pd.DataFrame,
    columns: list[str],
) -> tuple[np.ndarray, np.ndarray, list[float], list[list[float]]]:
    groups = frame["pitcher_id"].astype(str).to_numpy()
    splitter = GroupKFold(n_splits=5)
    dummy = np.zeros((len(frame), 1), np.float64)
    prediction = np.full(len(frame), np.nan, np.float64)
    beta = np.full(len(frame), np.nan, np.float64)
    penalties: list[float] = []
    gammas: list[list[float]] = []
    for train_index, validation_index in splitter.split(dummy, groups=groups):
        train = frame.iloc[train_index]
        validation = frame.iloc[validation_index]
        penalty = choose_penalty(train, columns)
        design = Design(columns).fit(train)
        gamma = fit_gamma(train, design, penalty)
        fold_prediction, fold_beta = predict(validation, design, gamma)
        prediction[validation_index] = fold_prediction
        beta[validation_index] = fold_beta
        penalties.append(float(penalty))
        gammas.append(gamma.tolist())
    if not np.isfinite(prediction).all() or not np.isfinite(beta).all():
        raise RuntimeError("Incomplete adaptive F OOF")
    return prediction, beta, penalties, gammas


def pitcher_bootstrap(
    frame: pd.DataFrame,
    baseline: np.ndarray,
    candidate: np.ndarray,
    repeats: int = 3000,
) -> dict[str, float]:
    y = frame[source.TARGET].to_numpy(np.float64)
    gain = (baseline - y) ** 2 - (candidate - y) ** 2
    totals = pd.DataFrame(
        {"pitcher": frame["pitcher_id"].astype(str), "gain": gain}
    ).groupby("pitcher", sort=False)["gain"].agg(["sum", "count"])
    rng = np.random.default_rng(20260830)
    values = np.empty(repeats, np.float64)
    sums = totals["sum"].to_numpy(np.float64)
    counts = totals["count"].to_numpy(np.float64)
    for index in range(repeats):
        sampled = rng.integers(0, len(totals), size=len(totals))
        values[index] = sums[sampled].sum() / counts[sampled].sum()
    scale = 100000.0 / float(y.mean() * (1.0 - y.mean()))
    return {
        "bootstrap_gain": float(gain.mean() * scale),
        "ci_025": float(np.quantile(values, 0.025) * scale),
        "ci_975": float(np.quantile(values, 0.975) * scale),
        "positive_probability": float(np.mean(values > 0.0)),
    }


def main() -> None:
    frame = load_frame()
    y = frame[source.TARGET].to_numpy(np.float64)
    baseline_design = Design([]).fit(frame)
    baseline, baseline_beta = predict(frame, baseline_design, np.empty(0))

    profiles = {
        "tailness": ["tailness"],
        "disagreement": ["model_disagreement"],
        "sample_n": ["log_pitcher_n"],
        "disagreement_sample_n": ["model_disagreement", "log_pitcher_n"],
    }
    rows = [
        {
            "profile": "f180_fixed",
            "brier": float(np.mean((baseline - y) ** 2)),
            "bss": bss(y, baseline),
            "gain_vs_f180": 0.0,
            "beta_mean": float(baseline_beta.mean()),
            "beta_std": float(baseline_beta.std()),
            "beta_min": float(baseline_beta.min()),
            "beta_max": float(baseline_beta.max()),
            "ci_025": np.nan,
            "ci_975": np.nan,
            "positive_probability": np.nan,
        }
    ]
    output = frame[
        [source.ID, source.TARGET, "pitcher_id", "game_month",
         "model_disagreement", "log_pitcher_n", "current"]
    ].copy()
    output["f180_fixed"] = baseline
    output["f180_beta"] = baseline_beta
    parameters: dict[str, dict] = {}

    tail_design = Design(["tailness"]).fit(frame)
    for gamma_value in (0.04, 0.06, 0.075, 0.09, 0.10):
        label = f"tail_fixed_{gamma_value:.3f}"
        candidate, candidate_beta = predict(
            frame, tail_design, np.asarray([gamma_value], np.float64)
        )
        confidence = pitcher_bootstrap(frame, baseline, candidate)
        score = bss(y, candidate)
        rows.append(
            {
                "profile": label,
                "brier": float(np.mean((candidate - y) ** 2)),
                "bss": score,
                "gain_vs_f180": score - bss(y, baseline),
                "beta_mean": float(candidate_beta.mean()),
                "beta_std": float(candidate_beta.std()),
                "beta_min": float(candidate_beta.min()),
                "beta_max": float(candidate_beta.max()),
                "ci_025": confidence["ci_025"],
                "ci_975": confidence["ci_975"],
                "positive_probability": confidence["positive_probability"],
            }
        )
        output[label] = candidate
        output[f"{label}_beta"] = candidate_beta

    for label, columns in profiles.items():
        print(f"Nested F gate: {label}", flush=True)
        oof, beta, penalties, gammas = nested_oof(frame, columns)
        confidence = pitcher_bootstrap(frame, baseline, oof)
        score = bss(y, oof)
        rows.append(
            {
                "profile": label,
                "brier": float(np.mean((oof - y) ** 2)),
                "bss": score,
                "gain_vs_f180": score - bss(y, baseline),
                "beta_mean": float(beta.mean()),
                "beta_std": float(beta.std()),
                "beta_min": float(beta.min()),
                "beta_max": float(beta.max()),
                "ci_025": confidence["ci_025"],
                "ci_975": confidence["ci_975"],
                "positive_probability": confidence["positive_probability"],
            }
        )
        output[label] = oof
        output[f"{label}_beta"] = beta

        final_penalty = choose_penalty(frame, columns)
        final_design = Design(columns).fit(frame)
        final_gamma = fit_gamma(frame, final_design, final_penalty)
        parameters[label] = {
            "base_beta": BASE_BETA,
            "beta_clip": [BETA_LOW, BETA_HIGH],
            "penalty": final_penalty,
            "gamma": final_gamma.tolist(),
            "design": final_design.state(),
            "fold_penalties": penalties,
            "fold_gammas": gammas,
            "uses_other_test_rows": False,
        }

    result = pd.DataFrame(rows).sort_values("brier")
    result.to_csv(RESULT_PATH, index=False)
    output.to_csv(OOF_PATH, index=False)
    PARAM_PATH.write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    print("\nRESULT", flush=True)
    print(result.to_string(index=False), flush=True)
    print("\nPARAMETERS", flush=True)
    print(json.dumps(parameters, indent=2), flush=True)


if __name__ == "__main__":
    main()
