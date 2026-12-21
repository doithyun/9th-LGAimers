"""Compact, strictly row-local features for the V42 offset-logloss model.

V41 does not aggregate evaluation rows.  The dynamic anchor and every feature
below are computed from the row itself plus states fitted on completed seasons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


V41_CAT_COLUMNS = (
    "v41_volume_regime",
    "v41_command_regime",
    "v41_anchor_regime",
)

V42_MISSING_FEATURES = (
    "v41_missing_current",
    "v41_missing_career",
    "v41_missing_formula",
    "v41_missing_recent1",
    "v41_missing_recent3",
    "v41_missing_recent5",
    "v41_recent_missing_count",
)


def _number(frame: pd.DataFrame, column: str, fallback: float) -> np.ndarray:
    if column not in frame:
        return np.full(len(frame), float(fallback), np.float64)
    return (
        pd.to_numeric(frame[column], errors="coerce")
        .fillna(float(fallback))
        .to_numpy(np.float64)
    )


def _row_fallback_number(
    frame: pd.DataFrame,
    column: str,
    fallback: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return numeric values with a same-row fallback and a missing flag.

    The fallback must be either scalar or length ``len(frame)``.  In
    particular, it must never be computed from other evaluation rows.
    """
    fallback_array = np.asarray(fallback, np.float64)
    if fallback_array.ndim == 0:
        fallback_array = np.full(len(frame), float(fallback_array), np.float64)
    elif fallback_array.shape != (len(frame),):
        raise ValueError(
            f"Invalid fallback shape for {column}: {fallback_array.shape}"
        )
    if column not in frame:
        return fallback_array.copy(), np.ones(len(frame), np.float64)
    value = pd.to_numeric(frame[column], errors="coerce").to_numpy(np.float64)
    missing = ~np.isfinite(value)
    return np.where(missing, fallback_array, value), missing.astype(np.float64)


def _logit(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(np.asarray(probability, np.float64), 0.02, 0.98)
    return np.log(probability) - np.log1p(-probability)


def add_v41_offset_features(
    frame: pd.DataFrame,
    v30_anchor: np.ndarray,
    dynamic_anchor: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Add robust anchor-disagreement and current-command features."""
    output = frame.copy()
    old = np.clip(np.asarray(v30_anchor, np.float64), 0.02, 0.98)
    anchor = np.clip(np.asarray(dynamic_anchor, np.float64), 0.02, 0.98)
    season_n = np.clip(_number(output, "v14_season_pitcher_n", 0.0), 0.0, None)
    reliability = season_n / (season_n + 80.0)
    current, missing_current = _row_fallback_number(
        output, "v28_success_smooth_80", anchor
    )
    career, missing_career = _row_fallback_number(
        output, "asof_pitcher_success_rate", anchor
    )
    expected, missing_formula = _row_fallback_number(
        output, "v33_expected_success", anchor
    )
    current = np.clip(current, 0.02, 0.98)
    career = np.clip(career, 0.02, 0.98)
    expected = np.clip(expected, 0.02, 0.98)
    reverse = np.clip(_number(output, "v33_expected_reverse", 0.23), 0.001, 0.95)
    middle = np.clip(_number(output, "v33_expected_middle", 0.15), 0.001, 0.95)
    ball = np.clip(_number(output, "v33_expected_ball", 0.37), 0.001, 0.95)
    strike = np.clip(_number(output, "v33_expected_strike", 0.44), 0.001, 0.95)
    recent1, missing_recent1 = _row_fallback_number(
        output, "asof_pitcher_prev1_game_success_rate", career
    )
    recent3, missing_recent3 = _row_fallback_number(
        output, "asof_pitcher_prev3_game_success_rate", career
    )
    recent5, missing_recent5 = _row_fallback_number(
        output, "asof_pitcher_prev5_game_success_rate", career
    )
    recent1 = np.clip(recent1, 0.0, 1.0)
    recent3 = np.clip(recent3, 0.0, 1.0)
    recent5 = np.clip(recent5, 0.0, 1.0)
    recent = 0.20 * recent1 + 0.30 * recent3 + 0.50 * recent5
    failure_union = 1.0 - (1.0 - reverse) * (1.0 - middle) * (1.0 - ball)
    command = strike - ball - 0.70 * middle - 0.35 * reverse

    output["v41_v30_anchor"] = old.astype(np.float32)
    output["v41_offset_anchor"] = anchor.astype(np.float32)
    output["v41_anchor_logit"] = _logit(anchor).astype(np.float32)
    output["v41_anchor_gap"] = (anchor - old).astype(np.float32)
    output["v41_anchor_gap_reliable"] = ((anchor - old) * reliability).astype(np.float32)
    output["v41_current_gap"] = (current - anchor).astype(np.float32)
    output["v41_current_gap_reliable"] = ((current - anchor) * reliability).astype(np.float32)
    output["v41_career_gap"] = (career - anchor).astype(np.float32)
    output["v41_formula_gap"] = (expected - anchor).astype(np.float32)
    output["v41_formula_gap_reliable"] = ((expected - anchor) * reliability).astype(np.float32)
    output["v41_expected_failure_union"] = failure_union.astype(np.float32)
    output["v41_success_union_gap"] = (expected - (1.0 - failure_union)).astype(np.float32)
    output["v41_expected_command"] = command.astype(np.float32)
    output["v41_recent_consensus"] = recent.astype(np.float32)
    output["v41_recent_gap"] = (recent - anchor).astype(np.float32)
    output["v41_recent_acceleration"] = (recent1 - recent5).astype(np.float32)
    output["v41_current_reliability"] = reliability.astype(np.float32)
    output["v41_anchor_uncertainty"] = np.sqrt(
        np.clip(anchor * (1.0 - anchor) / (season_n + 81.0), 0.0, None)
    ).astype(np.float32)
    output["v41_missing_current"] = missing_current.astype(np.float32)
    output["v41_missing_career"] = missing_career.astype(np.float32)
    output["v41_missing_formula"] = missing_formula.astype(np.float32)
    output["v41_missing_recent1"] = missing_recent1.astype(np.float32)
    output["v41_missing_recent3"] = missing_recent3.astype(np.float32)
    output["v41_missing_recent5"] = missing_recent5.astype(np.float32)
    output["v41_recent_missing_count"] = (
        missing_recent1 + missing_recent3 + missing_recent5
    ).astype(np.float32)

    output["v41_volume_regime"] = pd.cut(
        season_n,
        [-np.inf, 0, 29, 79, 199, 499, 999, 1499, np.inf],
        labels=[
            "zero", "1_29", "30_79", "80_199", "200_499",
            "500_999", "1000_1499", "1500_plus",
        ],
    ).astype(str)
    output["v41_command_regime"] = np.select(
        [middle >= 0.18, reverse >= 0.27, ball >= 0.42, strike >= 0.48],
        ["middle", "reverse", "ball", "strike"],
        default="balanced",
    ).astype(str)
    disagreement = np.abs(anchor - old) + np.abs(expected - anchor)
    output["v41_anchor_regime"] = pd.cut(
        disagreement,
        [-np.inf, 0.01, 0.025, 0.05, np.inf],
        labels=["agree", "small", "medium", "large"],
    ).astype(str)

    # Absolute season encourages a tree to extrapolate the 2019->2024 league
    # drift.  V41 instead reads the target-season regime from row-local as-of
    # values, which is the intended adaptation mechanism for 2025.
    output = output.drop(columns=["season"], errors="ignore")
    return output, anchor.astype(np.float32)


def ensure_v41_schema(
    frame: pd.DataFrame,
    columns: list[str],
    categories: list[str],
) -> pd.DataFrame:
    output = frame.reindex(columns=columns).copy()
    for column in categories:
        if column in output:
            output[column] = output[column].fillna("?").astype(str)
    return output
