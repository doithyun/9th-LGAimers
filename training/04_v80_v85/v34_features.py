"""V34 dynamic command anchor fitted without target-season labels.

The anchor combines the official career snapshot, a row-local current-season
posterior, and the prior-season Trackman pitch-mixture formula.  Every input is
available before the pitch and every Trackman state is from an earlier season.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


V34_CAT_COLUMNS = ("v34_anchor_regime",)


def _number(frame: pd.DataFrame, column: str, fallback: float) -> np.ndarray:
    if column not in frame:
        return np.full(len(frame), float(fallback), np.float64)
    return (
        pd.to_numeric(frame[column], errors="coerce")
        .fillna(float(fallback))
        .to_numpy(np.float64)
    )


def build_v34_anchor_features(
    frame: pd.DataFrame,
    global_rate: float,
    current_cap: float = 0.65,
    current_strength: float = 50.0,
    matched_formula_weight: float = 0.25,
    unmatched_formula_weight: float = 0.10,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return model features and the dynamic probability-space anchor.

    `v14_season_pitcher_n` and `v28_success_smooth_80` are reconstructed from
    the row's as-of snapshot and the immutable previous-season snapshot.  Test
    rows never update one another.
    """
    output = frame.copy()
    career_n = np.clip(_number(output, "asof_pitcher_n", 0.0), 0.0, None)
    career_rate = np.clip(
        _number(output, "asof_pitcher_success_rate", global_rate), 0.001, 0.999
    )
    career = (career_n * career_rate + 500.0 * global_rate) / (career_n + 500.0)

    season_n = np.clip(_number(output, "v14_season_pitcher_n", 0.0), 0.0, None)
    season_rate = np.clip(
        _number(output, "v28_success_smooth_80", global_rate), 0.001, 0.999
    )
    current_weight = current_cap * season_n / (season_n + current_strength)
    dynamic = (1.0 - current_weight) * career + current_weight * season_rate

    formula = np.clip(_number(output, "v33_expected_success", global_rate), 0.001, 0.999)
    matched = _number(output, "v33_tm_available", 0.0) > 0.5
    formula_weight = np.where(
        matched, matched_formula_weight, unmatched_formula_weight
    ).astype(np.float64)
    anchor = dynamic + formula_weight * (formula - dynamic)
    anchor = np.clip(anchor, 0.03, 0.97)

    output["v34_career_anchor"] = career.astype(np.float32)
    output["v34_current_anchor"] = season_rate.astype(np.float32)
    output["v34_current_weight"] = current_weight.astype(np.float32)
    output["v34_dynamic_anchor"] = dynamic.astype(np.float32)
    output["v34_formula_weight"] = formula_weight.astype(np.float32)
    output["v34_formula_gap"] = (formula - dynamic).astype(np.float32)
    output["v34_anchor"] = anchor.astype(np.float32)
    output["v34_anchor_uncertainty"] = np.sqrt(
        np.clip(anchor * (1.0 - anchor) / (season_n + 81.0), 0.0, None)
    ).astype(np.float32)
    output["v34_anchor_regime"] = np.select(
        [season_n < 30, season_n < 150, season_n < 600],
        ["cold", "small", "medium"],
        default="established",
    ).astype(str)
    return output, anchor.astype(np.float32)


def ensure_v34_schema(
    frame: pd.DataFrame,
    columns: list[str],
    categories: list[str],
) -> pd.DataFrame:
    output = frame.reindex(columns=columns).copy()
    for column in categories:
        if column in output:
            output[column] = output[column].fillna("?").astype(str)
    return output

