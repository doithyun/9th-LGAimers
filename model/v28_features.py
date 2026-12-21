"""V28 row-local features for detecting genuine current-season pitcher improvement.

The feature transform never aggregates evaluation rows.  Current-season rates are
reconstructed from the organiser-provided, pre-pitch cumulative columns and an
immutable snapshot fitted on official training history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from v14_features import (
    add_v14_current_season_features,
    apply_v14_inference_features,
    fit_v14_inference_state,
)
from v27_features import (
    CAT_COLUMNS,
    ID,
    TARGET,
    build_row_features,
    build_trackman_state,
    ensure_feature_schema,
    load_aligned_context,
    load_trackman_state,
    normalise_id,
    save_trackman_state,
)


V28_EXTRA_CATS = ("v28_experience_bucket", "v28_improvement_bucket")
V28_CAT_COLUMNS = (*CAT_COLUMNS, *V28_EXTRA_CATS)


def _number(
    frame: pd.DataFrame, column: str, fallback: float | pd.Series = 0.0
) -> pd.Series:
    if column not in frame:
        if isinstance(fallback, pd.Series):
            return pd.to_numeric(fallback, errors="coerce").reindex(frame.index)
        return pd.Series(np.float32(fallback), index=frame.index)
    values = pd.to_numeric(frame[column], errors="coerce")
    return values.fillna(fallback)


def _rate(
    frame: pd.DataFrame, column: str, fallback: float | pd.Series = 0.5
) -> pd.Series:
    return _number(frame, column, fallback).clip(0.001, 0.999)


def _v14_name(metric: str, suffix: str) -> str:
    return f"v14_season_pitcher_pitcher_{metric}_{suffix}"


def add_v28_shift_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add reliability-aware skill-shift features to a V14-enriched frame."""
    out = frame.copy()
    season_n = _number(out, "v14_season_pitcher_n").clip(lower=0)
    prior_success = _rate(out, _v14_name("success", "prior"))
    raw_success = _rate(out, _v14_name("success", "raw"), prior_success)

    out["v28_current_n_log"] = np.log1p(season_n).astype(np.float32)
    out["v28_experience_bucket"] = pd.cut(
        season_n,
        [-1, 0, 20, 80, 200, 600, np.inf],
        labels=["none", "tiny", "small", "medium", "large", "very_large"],
    ).astype(str)

    for strength in (30, 80, 200):
        smooth = _rate(out, _v14_name("success", f"true_smooth_{strength}"), prior_success)
        posterior_sd = _number(
            out, _v14_name("success", f"posterior_sd_{strength}"), 0.25
        ).clip(lower=1e-4)
        reliability = season_n / (season_n + strength)
        delta = smooth - prior_success
        out[f"v28_success_smooth_{strength}"] = smooth.astype(np.float32)
        out[f"v28_success_delta_{strength}"] = delta.astype(np.float32)
        out[f"v28_success_delta_reliable_{strength}"] = (
            delta * reliability
        ).astype(np.float32)
        out[f"v28_success_delta_z_{strength}"] = (
            delta / posterior_sd
        ).clip(-5, 5).astype(np.float32)

    raw_delta = raw_success - prior_success
    out["v28_success_delta_raw"] = raw_delta.astype(np.float32)
    out["v28_success_delta_raw_reliable"] = (
        raw_delta * season_n / (season_n + 80.0)
    ).astype(np.float32)

    component_deltas: dict[str, pd.Series] = {}
    for metric in ("reverse", "middle", "ball", "strike"):
        prior = _rate(out, _v14_name(metric, "prior"))
        smooth = _rate(out, _v14_name(metric, "true_smooth_80"), prior)
        delta = smooth - prior
        component_deltas[metric] = delta
        out[f"v28_{metric}_delta_80"] = delta.astype(np.float32)

    command_improvement = (
        out["v28_success_delta_80"].astype(float)
        - 0.20 * component_deltas["reverse"]
        - 0.25 * component_deltas["middle"]
        - 0.15 * component_deltas["ball"]
        + 0.10 * component_deltas["strike"]
    )
    out["v28_command_improvement"] = command_improvement.astype(np.float32)
    out["v28_command_improvement_reliable"] = (
        command_improvement * season_n / (season_n + 80.0)
    ).astype(np.float32)
    out["v28_improvement_bucket"] = pd.cut(
        out["v28_success_delta_80"],
        [-np.inf, -0.03, -0.01, 0.01, 0.03, np.inf],
        labels=["down_large", "down", "stable", "up", "up_large"],
    ).astype(str)

    recent = _rate(out, "v27_recent_success", prior_success)
    out["v28_recent_vs_current_80"] = (
        recent - out["v28_success_smooth_80"].astype(float)
    ).astype(np.float32)
    out["v28_recent_current_blend"] = (
        0.60 * out["v28_success_smooth_80"].astype(float) + 0.40 * recent
    ).astype(np.float32)

    tm_control = _rate(out, "tm_context_expected_control", prior_success)
    tm_reliability = _number(out, "tm_context_reliability").clip(0, 1)
    tm_available = _number(out, "tm_available").clip(0, 1)
    current_80 = out["v28_success_smooth_80"].astype(float)
    out["v28_current_vs_tm_control"] = (current_80 - tm_control).astype(np.float32)
    out["v28_current_vs_tm_control_reliable"] = (
        (current_80 - tm_control) * tm_reliability * tm_available
    ).astype(np.float32)

    release_shift = sum(
        _number(out, f"tm_context_{metric}_shift_z") for metric in ("extension", "rel_height", "rel_side")
    ) / 3.0
    release_variability = sum(
        _number(out, f"tm_context_{metric}_std_ratio", 1.0)
        for metric in ("extension", "rel_height", "rel_side")
    ) / 3.0
    out["v28_release_shift_mean"] = release_shift.astype(np.float32)
    out["v28_release_variability_mean"] = release_variability.astype(np.float32)
    out["v28_improvement_x_release_stability"] = (
        out["v28_success_delta_reliable_80"].astype(float)
        / np.maximum(release_variability, 0.5)
    ).astype(np.float32)

    pitchmix_n = _number(out, "v14_season_pitchmix_n").clip(lower=0)
    pitchmix_distance = pd.Series(0.0, index=out.index)
    for group in ("fastball", "breaking", "offspeed"):
        current_mix = _rate(
            out,
            f"v14_season_pitchmix_pitcher_{group}_true_smooth_60",
            _rate(out, f"asof_pitcher_{group}_rate", 1.0 / 3.0),
        )
        tm_mix = _rate(out, f"tm_pitch_{group}", current_mix)
        delta = current_mix - tm_mix
        out[f"v28_{group}_current_vs_tm"] = delta.astype(np.float32)
        pitchmix_distance = pitchmix_distance + delta.abs()
    out["v28_pitchmix_tm_distance"] = (
        pitchmix_distance * pitchmix_n / (pitchmix_n + 60.0) * tm_available
    ).astype(np.float32)
    return out


def build_v28_training_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Chronological transformation for forward validation/training."""
    return add_v28_shift_features(add_v14_current_season_features(raw))


def build_v28_inference_frame(raw: pd.DataFrame, inference_state: dict) -> pd.DataFrame:
    """Row-independent inference transformation using only train-fitted state."""
    return add_v28_shift_features(apply_v14_inference_features(raw, inference_state))


def build_v28_row_features(rows: pd.DataFrame, trackman_state: dict) -> pd.DataFrame:
    """Combine V27 Trackman/context features with explicit skill-shift features."""
    return add_v28_shift_features(build_row_features(rows, trackman_state))


def ensure_v28_schema(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    output = ensure_feature_schema(frame, feature_columns)
    for column in V28_EXTRA_CATS:
        if column in output:
            output[column] = output[column].fillna("?").astype(str)
    return output


__all__ = [
    "ID", "TARGET", "V28_CAT_COLUMNS", "add_v14_current_season_features",
    "apply_v14_inference_features", "fit_v14_inference_state",
    "build_trackman_state", "load_trackman_state", "save_trackman_state",
    "load_aligned_context", "build_v28_training_frame", "build_v28_inference_frame",
    "build_v28_row_features", "ensure_v28_schema",
]
