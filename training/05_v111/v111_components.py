"""Strict row-local inference components for the frozen V111 safe stack.

This module is copied into the submission package.  It deliberately contains
no training-data reader and no operation that pools evaluation rows.  V95
uses a frozen prior-season state plus fields from the current row.  V91 uses
frozen prior-F lookup dictionaries plus fields from the current row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


V95_TYPES = ("fastball", "breaking", "offspeed", "other")

RAW_NUMERIC = [
    "game_month",
    "game_dayofweek",
    "inning",
    "balls_before",
    "strikes_before",
    "outs_before",
    "run_top_before",
    "run_bot_before",
    "run_total_before",
    "score_diff_home",
    "score_diff_pitcher_team",
    "runner_on_1b",
    "runner_on_2b",
    "runner_on_3b",
    "num_runners_on",
    "home_win_expectancy",
    "away_win_expectancy",
    "li",
    "asof_pitcher_n",
    "asof_pitcher_success_rate",
    "asof_pitcher_reverse_rate",
    "asof_pitcher_middle_rate",
    "asof_pitcher_ball_rate",
    "asof_pitcher_strike_rate",
    "asof_pitcher_prev1_game_success_rate",
    "asof_pitcher_prev3_game_success_rate",
    "asof_pitcher_prev5_game_success_rate",
    "asof_pitcher_prev1_game_middle_rate",
    "asof_pitcher_prev3_game_middle_rate",
    "asof_pitcher_prev5_game_middle_rate",
    "asof_batter_n",
    "asof_batter_success_rate",
    "asof_batter_middle_rate",
    "asof_pitcher_pitchmix_n",
    "asof_pitcher_fastball_rate",
    "asof_pitcher_breaking_rate",
    "asof_pitcher_offspeed_rate",
]

RAW_CATEGORICAL = [
    "top_bottom",
    "base_state",
    "pitcher_hand",
    "batter_hand",
]

ID_CATEGORICAL = [
    "pitcher_id",
    "batter_id",
    "pitcher_team_id",
    "batter_team_id",
]

DERIVED_NUMERIC = [
    "log_pitcher_n",
    "log_batter_n",
    "log_pitchmix_n",
    "pitcher_reliability_80",
    "pitcher_success_smooth_20",
    "pitcher_success_smooth_80",
    "pitcher_success_smooth_200",
    "recent_success_consensus",
    "recent_success_acceleration",
    "recent_middle_consensus",
    "current_vs_recent_success",
    "command_rate",
    "failure_union",
]

DERIVED_CATEGORICAL = [
    "count_state",
    "hand_matchup",
    "inning_bucket",
    "pressure_bucket",
    "score_bucket",
    "runner_out_state",
]

PRIOR_F_NUMERIC = [
    "prev_f_pitcher_log_n",
    "prev_f_pitcher_reliability",
    "prev_f_pitcher_centered",
    "prev_f_batter_log_n",
    "prev_f_batter_reliability",
    "prev_f_batter_centered",
]


def _numeric(rows: pd.DataFrame, column: str) -> pd.Series:
    """Coerce one current-row field without consulting any other row."""
    return pd.to_numeric(rows[column], errors="coerce")


def _finite_consensus(
    rows: pd.DataFrame,
    columns: list[str],
    fallback: pd.Series,
) -> pd.Series:
    """Within-row consensus across fixed fields; never across observations."""
    values = np.column_stack(
        [_numeric(rows, column).to_numpy(np.float64) for column in columns]
    )
    finite = np.isfinite(values)
    total = np.where(finite, values, 0.0).sum(axis=1)
    count = finite.sum(axis=1)
    fallback_values = pd.to_numeric(fallback, errors="coerce").to_numpy(np.float64)
    result = np.divide(
        total,
        count,
        out=np.full(len(rows), np.nan, dtype=np.float64),
        where=count > 0,
    )
    result = np.where(np.isfinite(result), result, fallback_values)
    result = np.where(np.isfinite(result), result, 0.5)
    return pd.Series(result, index=rows.index)


def _map_frozen(
    keys: pd.Series,
    lookup: dict[str, tuple[float, float, float]],
    position: int,
) -> np.ndarray:
    """Map one ID to one scalar saved from official prior-season F rows."""
    return np.asarray(
        [
            float(lookup.get(str(value), (0.0, 0.0, 0.0))[position])
            for value in keys
        ],
        dtype=np.float64,
    )


def build_f_features(rows: pd.DataFrame, prior_state: dict) -> pd.DataFrame:
    """Build the frozen V91 feature recipe with strictly row-local fallbacks."""
    frame = rows.copy()
    expected_target = int(prior_state["target_season"])
    season = pd.to_numeric(frame["season"], errors="coerce")
    if len(frame) and not season.eq(expected_target).all():
        raise ValueError(
            f"V111 F state targets {expected_target}, received another season"
        )

    for column in RAW_NUMERIC:
        frame[column] = _numeric(frame, column)

    pitcher_lookup = prior_state["pitcher"]
    batter_lookup = prior_state["batter"]
    for position, suffix in enumerate(("log_n", "reliability", "centered")):
        frame[f"prev_f_pitcher_{suffix}"] = _map_frozen(
            frame["pitcher_id"], pitcher_lookup, position
        )
        frame[f"prev_f_batter_{suffix}"] = _map_frozen(
            frame["batter_id"], batter_lookup, position
        )

    pitcher_n = frame["asof_pitcher_n"].fillna(0.0).clip(lower=0.0)
    batter_n = frame["asof_batter_n"].fillna(0.0).clip(lower=0.0)
    mix_n = frame["asof_pitcher_pitchmix_n"].fillna(0.0).clip(lower=0.0)
    pitcher_success = frame["asof_pitcher_success_rate"]
    recent = _finite_consensus(
        frame,
        [
            "asof_pitcher_prev1_game_success_rate",
            "asof_pitcher_prev3_game_success_rate",
            "asof_pitcher_prev5_game_success_rate",
        ],
        pitcher_success,
    )
    recent_middle = _finite_consensus(
        frame,
        [
            "asof_pitcher_prev1_game_middle_rate",
            "asof_pitcher_prev3_game_middle_rate",
            "asof_pitcher_prev5_game_middle_rate",
        ],
        frame["asof_pitcher_middle_rate"],
    )

    frame["log_pitcher_n"] = np.log1p(pitcher_n)
    frame["log_batter_n"] = np.log1p(batter_n)
    frame["log_pitchmix_n"] = np.log1p(mix_n)
    frame["pitcher_reliability_80"] = pitcher_n / (pitcher_n + 80.0)
    for strength in (20.0, 80.0, 200.0):
        frame[f"pitcher_success_smooth_{int(strength)}"] = (
            pitcher_n * pitcher_success.fillna(0.5) + strength * 0.5
        ) / (pitcher_n + strength)
    frame["recent_success_consensus"] = recent
    frame["recent_success_acceleration"] = (
        frame["asof_pitcher_prev1_game_success_rate"].fillna(recent)
        - frame["asof_pitcher_prev5_game_success_rate"].fillna(recent)
    )
    frame["recent_middle_consensus"] = recent_middle
    frame["current_vs_recent_success"] = pitcher_success.fillna(recent) - recent
    frame["command_rate"] = (
        frame["asof_pitcher_ball_rate"].fillna(0.0)
        + frame["asof_pitcher_strike_rate"].fillna(0.0)
    )
    frame["failure_union"] = (
        frame["asof_pitcher_reverse_rate"].fillna(0.0)
        + frame["asof_pitcher_middle_rate"].fillna(0.0)
    )

    frame["count_state"] = (
        frame["balls_before"].fillna(-1).astype(int).astype(str)
        + "_"
        + frame["strikes_before"].fillna(-1).astype(int).astype(str)
    )
    frame["hand_matchup"] = (
        frame["pitcher_hand"].astype("string").fillna("NA")
        + "_"
        + frame["batter_hand"].astype("string").fillna("NA")
    )
    frame["inning_bucket"] = pd.cut(
        frame["inning"],
        bins=[-np.inf, 3, 6, 8, np.inf],
        labels=["1_3", "4_6", "7_8", "9_plus"],
    ).astype("string")
    frame["pressure_bucket"] = pd.cut(
        frame["li"],
        bins=[-np.inf, 0.7, 1.5, np.inf],
        labels=["low", "mid", "high"],
    ).astype("string")
    frame["score_bucket"] = pd.cut(
        frame["score_diff_pitcher_team"],
        bins=[-np.inf, -3, -1, 1, 3, np.inf],
        labels=["trail_big", "trail", "close", "lead", "lead_big"],
    ).astype("string")
    frame["runner_out_state"] = (
        frame["num_runners_on"].fillna(-1).astype(int).astype(str)
        + "_"
        + frame["outs_before"].fillna(-1).astype(int).astype(str)
    )

    for column in PRIOR_F_NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    for column in RAW_CATEGORICAL + ID_CATEGORICAL + DERIVED_CATEGORICAL:
        frame[column] = frame[column].astype("string").fillna("__NA__").astype(str)
    return frame


def feature_layout(spec: dict) -> tuple[list[str], list[str]]:
    numeric = [*RAW_NUMERIC, *DERIVED_NUMERIC]
    categorical = [*RAW_CATEGORICAL, *DERIVED_CATEGORICAL]
    if spec.get("use_prior_f"):
        numeric += PRIOR_F_NUMERIC
    if spec.get("use_tm"):
        raise ValueError("Frozen V111/V91 recipe excludes TrackMan features")
    if spec.get("use_ids"):
        categorical += ID_CATEGORICAL
    return numeric, categorical


def model_matrix(
    features: pd.DataFrame,
    spec: dict,
) -> tuple[pd.DataFrame, list[str]]:
    numeric, categorical = feature_layout(spec)
    matrix = features[numeric + categorical].copy()
    for column in numeric:
        matrix[column] = pd.to_numeric(matrix[column], errors="coerce")
    for column in categorical:
        matrix[column] = (
            matrix[column].astype("string").fillna("__NA__").astype(str)
        )
    return matrix, categorical


def _logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float64), 0.02, 0.98)
    return np.log(clipped) - np.log1p(-clipped)


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float64), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def v95_transform(
    rows: pd.DataFrame,
    state: dict,
    current_strength: float,
    context_gate: float,
) -> np.ndarray:
    """Exact frozen V95 signal, using only state and each current row."""
    if not len(rows):
        return np.empty(0, dtype=np.float64)
    pitcher_index = (
        rows["pitcher_id"].astype(str).map(state["pmap"]).fillna(-1).to_numpy(int)
    )
    known = pitcher_index >= 0
    safe = np.clip(pitcher_index, 0, len(state["pitchers"]) - 1)
    prior_mix = state["pmix"][safe].copy()
    prior_mix[~known] = state["global_mix"]

    current_n = (
        _numeric(rows, "asof_pitcher_pitchmix_n")
        .fillna(0.0)
        .clip(lower=0.0)
        .to_numpy(np.float64)
    )
    current = np.column_stack(
        [
            _numeric(rows, "asof_pitcher_fastball_rate").to_numpy(np.float64),
            _numeric(rows, "asof_pitcher_breaking_rate").to_numpy(np.float64),
            _numeric(rows, "asof_pitcher_offspeed_rate").to_numpy(np.float64),
        ]
    )
    other = 1.0 - np.where(np.isfinite(current), current, 0.0).sum(axis=1)
    current = np.column_stack([current, other])
    valid = (
        np.isfinite(current).all(axis=1)
        & (current.min(axis=1) >= -1e-4)
        & (current.sum(axis=1) > 0.5)
    )
    current = np.where(np.isfinite(current), np.maximum(current, 0.0), 0.0)
    current /= np.maximum(current.sum(axis=1, keepdims=True), 1e-9)
    reliability = (current_n / (current_n + float(current_strength))) * valid
    overall_mix = (
        (1.0 - reliability[:, None]) * prior_mix
        + reliability[:, None] * current
    )

    count_state = (
        _numeric(rows, "balls_before")
        .fillna(0.0)
        .clip(0, 3)
        .to_numpy(int)
        * 3
        + _numeric(rows, "strikes_before")
        .fillna(0.0)
        .clip(0, 2)
        .to_numpy(int)
    )
    old_context = state["context_mix"][safe, count_state]
    ratio = np.clip(old_context / np.maximum(prior_mix, 1e-4), 0.4, 2.5)
    contextual = overall_mix * ratio
    contextual /= np.maximum(contextual.sum(axis=1, keepdims=True), 1e-9)
    context_n = state["context_n"][safe, count_state]
    context_reliability = (
        context_n / (context_n + float(context_gate))
    ) * known
    contextual = (
        (1.0 - context_reliability[:, None]) * overall_mix
        + context_reliability[:, None] * contextual
    )
    rate = state["type_rate"][safe].copy()
    rate[~known] = state["global_rate"]
    expected = (contextual * rate).sum(axis=1)
    baseline = (prior_mix * rate).sum(axis=1)
    raw_signal = np.clip(_logit(expected) - _logit(baseline), -0.25, 0.25)
    return (
        raw_signal
        * known
        * (
            0.35
            + 0.65
            * np.clip(state["count"][safe].sum(axis=1) / 600.0, 0.0, 1.0)
        )
    )


def apply_v95(
    base_prediction: np.ndarray,
    signal: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Frozen V95 logit-space correction."""
    return sigmoid(_logit(base_prediction) + float(scale) * signal)
