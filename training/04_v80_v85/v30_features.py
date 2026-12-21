"""Forward-only V30 state: prior residual persistence and Trackman trends.

Every state is fitted from seasons strictly earlier than ``target_year``.
Inference transforms are row-independent and never aggregate evaluation rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from v27_features import MECHANICS, normalise_group, normalise_id


V30_EXTRA_CATS = (
    "v30_roster_status",
    "v30_prior_residual_bucket",
    "v30_tm_trend_bucket",
)

_V14_KEEP_EXACT = {
    "v14_pitcher_previous_gap",
    "v14_batter_previous_gap",
    "v14_season_pitcher_n",
    "v14_season_pitcher_log_n",
    "v14_season_pitcher_is_new",
    "v14_season_pitcher_career_share",
    "v14_season_pitcher_reliability_30",
    "v14_season_pitcher_reliability_80",
    "v14_season_pitcher_reliability_200",
    "v14_season_pitchmix_n",
    "v14_season_pitchmix_log_n",
    "v14_season_pitchmix_is_new",
    "v14_season_pitchmix_reliability_60",
    "v14_season_batter_n",
    "v14_season_batter_log_n",
    "v14_season_batter_is_new",
    "v14_season_batter_reliability_60",
}
_V14_KEEP_SUFFIXES = (
    "_prior",
    "_raw",
    "_delta_prior",
    "_true_smooth_60",
    "_true_smooth_80",
    "_posterior_sd_80",
)


def _numeric(series, fallback=0.0):
    return pd.to_numeric(series, errors="coerce").fillna(fallback)


def _normalise_ids(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in ("pitcher_id", "batter_id", "pitcher_team_id", "batter_hand"):
        if column in out:
            out[column] = out[column].map(normalise_id)
    return out


def _last_two(table: pd.DataFrame, key: str, target_year: int, prefix: str) -> pd.DataFrame:
    history = table.loc[table.season.lt(target_year)].copy()
    history = history.sort_values([key, "season"], ascending=[True, False], kind="stable")
    history["_rank"] = history.groupby(key, sort=False).cumcount()
    value_columns = [column for column in history if column not in {key, "_rank"}]
    last = history.loc[history._rank.eq(0), [key, *value_columns]].rename(
        columns={column: f"{prefix}_last_{column}" for column in value_columns}
    )
    previous = history.loc[history._rank.eq(1), [key, *value_columns]].rename(
        columns={column: f"{prefix}_previous_{column}" for column in value_columns}
    )
    return last.merge(previous, on=key, how="left", validate="one_to_one")


def _shrunken_context(
    source: pd.DataFrame,
    keys: list[str],
    pitcher_prior: pd.DataFrame,
    strength: float,
    prefix: str,
) -> pd.DataFrame:
    grouped = source.groupby(keys, as_index=False, observed=True).agg(
        _n=("_residual", "size"), _sum=("_residual", "sum")
    )
    grouped = grouped.merge(
        pitcher_prior[["pitcher_id", "v30_prior_residual"]],
        on="pitcher_id",
        how="left",
        validate="many_to_one",
    )
    prior = _numeric(grouped.v30_prior_residual, 0.0)
    grouped[f"{prefix}_n_log"] = np.log1p(grouped._n).astype(np.float32)
    grouped[f"{prefix}_residual"] = (
        (grouped._sum + strength * prior) / (grouped._n + strength)
    ).astype(np.float32)
    return grouped[[*keys, f"{prefix}_n_log", f"{prefix}_residual"]]


def _build_official_state(raw: pd.DataFrame, target_year: int) -> dict:
    history = _normalise_ids(raw.loc[raw.season.lt(target_year)].copy())
    if history.empty:
        raise ValueError(f"No official history before {target_year}")
    y = _numeric(history.control_success)
    global_rate = float(y.mean())
    anchor = _numeric(history.asof_pitcher_success_rate, global_rate).clip(0, 1)
    history["_anchor"] = anchor
    history["_residual"] = y - anchor

    pitcher_season = history.groupby(
        ["pitcher_id", "season"], as_index=False, observed=True
    ).agg(
        pitch_n=("control_success", "size"),
        success=("control_success", "mean"),
        anchor=("_anchor", "mean"),
        residual=("_residual", "mean"),
        middle=("asof_pitcher_middle_rate", "last"),
        ball=("asof_pitcher_ball_rate", "last"),
        strike=("asof_pitcher_strike_rate", "last"),
    )
    pitcher = _last_two(pitcher_season, "pitcher_id", target_year, "v30_pitcher")
    career = history.groupby("pitcher_id", as_index=False, observed=True).agg(
        v30_career_n=("control_success", "size"),
        v30_career_success=("control_success", "mean"),
        v30_career_residual=("_residual", "mean"),
        v30_career_seasons=("season", "nunique"),
    )
    pitcher = pitcher.merge(career, on="pitcher_id", how="left", validate="one_to_one")
    last_n = _numeric(pitcher.v30_pitcher_last_pitch_n)
    last_residual = _numeric(pitcher.v30_pitcher_last_residual)
    pitcher["v30_prior_residual"] = (
        last_residual * last_n / (last_n + 250.0)
    ).astype(np.float32)
    previous_n = _numeric(pitcher.get("v30_pitcher_previous_pitch_n", 0.0))
    last_success = _numeric(pitcher.v30_pitcher_last_success, global_rate)
    previous_success = _numeric(
        pitcher.get("v30_pitcher_previous_success", np.nan), last_success
    )
    trend_reliability = np.minimum(last_n, previous_n) / (
        np.minimum(last_n, previous_n) + 300.0
    )
    pitcher["v30_prior_success_trend"] = (
        (last_success - previous_success) * trend_reliability
    ).astype(np.float32)
    pitcher["v30_prior_usage_trend"] = (
        np.log1p(last_n) - np.log1p(previous_n)
    ).clip(-4, 4).astype(np.float32)
    pitcher["v30_last_season_gap"] = (
        target_year - _numeric(pitcher.v30_pitcher_last_season, target_year - 1)
    ).clip(1, 20).astype(np.float32)

    last_year_lookup = pitcher[["pitcher_id", "v30_pitcher_last_season"]].rename(
        columns={"v30_pitcher_last_season": "season"}
    )
    latest = history.merge(
        last_year_lookup, on=["pitcher_id", "season"], how="inner", validate="many_to_one"
    )
    count_state = _shrunken_context(
        latest,
        ["pitcher_id", "balls_before", "strikes_before"],
        pitcher,
        90.0,
        "v30_count",
    )
    hand_state = _shrunken_context(
        latest,
        ["pitcher_id", "batter_hand"],
        pitcher,
        120.0,
        "v30_hand",
    )

    batter_season = history.groupby(
        ["batter_id", "season"], as_index=False, observed=True
    ).agg(
        batter_n=("control_success", "size"),
        batter_residual=("_residual", "mean"),
    )
    batter = _last_two(batter_season, "batter_id", target_year, "v30_batter")
    batter_n = _numeric(batter.v30_batter_last_batter_n)
    batter["v30_batter_prior_residual"] = (
        _numeric(batter.v30_batter_last_batter_residual)
        * batter_n
        / (batter_n + 250.0)
    ).astype(np.float32)

    team_season = history.groupby(
        ["pitcher_team_id", "season"], as_index=False, observed=True
    ).agg(team_n=("control_success", "size"), team_residual=("_residual", "mean"))
    team = _last_two(team_season, "pitcher_team_id", target_year, "v30_team")
    team_n = _numeric(team.v30_team_last_team_n)
    team["v30_team_prior_residual"] = (
        _numeric(team.v30_team_last_team_residual) * team_n / (team_n + 1000.0)
    ).astype(np.float32)
    return {
        "global_rate": global_rate,
        "pitcher": pitcher,
        "count": count_state,
        "hand": hand_state,
        "batter": batter,
        "team": team,
    }


def _build_trackman_state(
    raw: pd.DataFrame, aligned: pd.DataFrame, target_year: int
) -> pd.DataFrame:
    history = aligned.loc[aligned.season.lt(target_year)].copy()
    if "game_month" not in history:
        context = raw[["row_id", "game_month"]]
        history = history.merge(context, on="row_id", how="left", validate="one_to_one")
    history["pitcher_id"] = history.pitcher_id.map(normalise_id)
    history["pitch_type_group"] = normalise_group(history.pitch_type_group)
    history["control_success"] = _numeric(history.control_success)
    for column in MECHANICS:
        history[column] = pd.to_numeric(history[column], errors="coerce")

    named = {
        "tm_n": ("control_success", "size"),
        "tm_control": ("control_success", "mean"),
    }
    for column in MECHANICS:
        named[f"tm_{column}_mean"] = (column, "mean")
        named[f"tm_{column}_std"] = (column, "std")
    seasonal = history.groupby(
        ["pitcher_id", "season"], as_index=False, observed=True
    ).agg(**named)
    counts = pd.crosstab(
        [history.pitcher_id, history.season], history.pitch_type_group
    ).reindex(columns=["fastball", "breaking", "offspeed", "other"], fill_value=0)
    mix = counts.div(counts.sum(axis=1), axis=0).add_prefix("tm_mix_").reset_index()
    control = history.pivot_table(
        index=["pitcher_id", "season"],
        columns="pitch_type_group",
        values="control_success",
        aggfunc="mean",
    ).reindex(columns=["fastball", "breaking", "offspeed", "other"])
    control = control.add_prefix("tm_control_").reset_index()
    seasonal = seasonal.merge(mix, on=["pitcher_id", "season"], how="left")
    seasonal = seasonal.merge(control, on=["pitcher_id", "season"], how="left")
    pitcher = _last_two(seasonal, "pitcher_id", target_year, "v30_tm")

    for column in [c for c in seasonal if c not in {"pitcher_id", "season"}]:
        last = _numeric(pitcher.get(f"v30_tm_last_{column}", np.nan))
        previous = _numeric(pitcher.get(f"v30_tm_previous_{column}", np.nan), last)
        reliability = np.minimum(
            _numeric(pitcher.get("v30_tm_last_tm_n", 0.0)),
            _numeric(pitcher.get("v30_tm_previous_tm_n", 0.0)),
        )
        reliability = reliability / (reliability + 150.0)
        pitcher[f"v30_tm_trend_{column}"] = ((last - previous) * reliability).astype(np.float32)

    last_lookup = pitcher[["pitcher_id", "v30_tm_last_season"]].rename(
        columns={"v30_tm_last_season": "season"}
    )
    latest = history.merge(
        last_lookup, on=["pitcher_id", "season"], how="inner", validate="many_to_one"
    )
    latest["_half"] = np.where(_numeric(latest.game_month, 6).ge(7), "late", "early")
    half_named = {"half_control": ("control_success", "mean")}
    for column in MECHANICS:
        half_named[f"half_{column}_mean"] = (column, "mean")
        half_named[f"half_{column}_std"] = (column, "std")
    halves = latest.groupby(
        ["pitcher_id", "_half"], as_index=False, observed=True
    ).agg(**half_named)
    early = halves.loc[halves._half.eq("early")].drop(columns="_half")
    late = halves.loc[halves._half.eq("late")].drop(columns="_half")
    early = early.rename(columns={c: f"_early_{c}" for c in early if c != "pitcher_id"})
    late = late.rename(columns={c: f"_late_{c}" for c in late if c != "pitcher_id"})
    half = early.merge(late, on="pitcher_id", how="outer", validate="one_to_one")
    for column in half_named:
        early_value = _numeric(half.get(f"_early_{column}", np.nan))
        late_value = _numeric(half.get(f"_late_{column}", np.nan), early_value)
        half[f"v30_tm_half_delta_{column}"] = (late_value - early_value).astype(np.float32)
    half = half[["pitcher_id", *[c for c in half if c.startswith("v30_tm_half_delta_")]]]
    return pitcher.merge(half, on="pitcher_id", how="left", validate="one_to_one")


def build_v30_state(
    raw: pd.DataFrame, aligned: pd.DataFrame, target_year: int
) -> dict:
    official = _build_official_state(raw, target_year)
    pitcher = official["pitcher"].merge(
        _build_trackman_state(raw, aligned, target_year),
        on="pitcher_id",
        how="left",
        validate="one_to_one",
    )
    official["pitcher"] = pitcher
    numeric_columns = [
        column
        for table_name in ("pitcher", "count", "hand", "batter", "team")
        for column in official[table_name].columns
        if column not in {"pitcher_id", "batter_id", "pitcher_team_id", "batter_hand"}
        and pd.api.types.is_numeric_dtype(official[table_name][column])
    ]
    defaults = {}
    for table_name in ("pitcher", "count", "hand", "batter", "team"):
        table = official[table_name]
        for column in numeric_columns:
            if column in table:
                value = pd.to_numeric(table[column], errors="coerce").median()
                if pd.notna(value):
                    numeric_value = float(value)
                    defaults[column] = numeric_value if np.isfinite(numeric_value) else 0.0
                else:
                    defaults[column] = 0.0
    official.update(
        {
            "version": "v30_forward_state_1",
            "target_year": int(target_year),
            "defaults": defaults,
        }
    )
    return official


def transform_v30(rows: pd.DataFrame, state: dict) -> pd.DataFrame:
    if state.get("version") != "v30_forward_state_1":
        raise ValueError("Invalid V30 state")
    out = _normalise_ids(rows)
    out = out.merge(state["pitcher"], on="pitcher_id", how="left", validate="many_to_one")
    out = out.merge(
        state["count"],
        on=["pitcher_id", "balls_before", "strikes_before"],
        how="left",
        validate="many_to_one",
    )
    out = out.merge(
        state["hand"],
        on=["pitcher_id", "batter_hand"],
        how="left",
        validate="many_to_one",
    )
    out = out.merge(state["batter"], on="batter_id", how="left", validate="many_to_one")
    out = out.merge(
        state["team"], on="pitcher_team_id", how="left", validate="many_to_one"
    )
    for column, fallback in state["defaults"].items():
        if column in out:
            out[column] = pd.to_numeric(out[column], errors="coerce").fillna(fallback).astype(np.float32)

    last_n = _numeric(out.get("v30_pitcher_last_pitch_n", 0.0)).clip(lower=0)
    gap = _numeric(out.get("v30_last_season_gap", 99.0), 99.0)
    out["v30_roster_status"] = np.select(
        [
            last_n.le(0),
            gap.gt(1),
            last_n.lt(150),
            last_n.ge(1500),
        ],
        ["rookie", "returner", "limited", "workhorse"],
        default="regular",
    ).astype(str)
    prior_residual = _numeric(out.get("v30_prior_residual", 0.0))
    out["v30_prior_residual_bucket"] = pd.cut(
        prior_residual,
        [-np.inf, -0.025, -0.008, 0.008, 0.025, np.inf],
        labels=["low_large", "low", "neutral", "high", "high_large"],
    ).astype(str)
    tm_trend = _numeric(out.get("v30_tm_trend_tm_control", 0.0))
    out["v30_tm_trend_bucket"] = pd.cut(
        tm_trend,
        [-np.inf, -0.015, -0.004, 0.004, 0.015, np.inf],
        labels=["down_large", "down", "stable", "up", "up_large"],
    ).astype(str)

    current = _numeric(
        out.get("v28_success_smooth_80", out.get("asof_pitcher_success_rate", state["global_rate"])),
        state["global_rate"],
    ).clip(0, 1)
    last_success = _numeric(
        out.get("v30_pitcher_last_success", state["global_rate"]), state["global_rate"]
    ).clip(0, 1)
    current_n = _numeric(out.get("v14_season_pitcher_n", 0.0)).clip(lower=0)
    out["v30_current_vs_last_success"] = (current - last_success).astype(np.float32)
    out["v30_current_vs_last_reliable"] = (
        (current - last_success) * current_n / (current_n + 100.0)
    ).astype(np.float32)
    out["v30_residual_persistence_x_current"] = (
        prior_residual * current_n / (current_n + 80.0)
    ).astype(np.float32)
    out["v30_count_minus_pitcher_residual"] = (
        _numeric(out.get("v30_count_residual", prior_residual)) - prior_residual
    ).astype(np.float32)
    out["v30_hand_minus_pitcher_residual"] = (
        _numeric(out.get("v30_hand_residual", prior_residual)) - prior_residual
    ).astype(np.float32)
    return out


def make_v30_anchor(frame: pd.DataFrame, global_rate: float) -> np.ndarray:
    career_n = _numeric(frame.asof_pitcher_n).clip(lower=0).to_numpy(float)
    career_rate = _numeric(frame.asof_pitcher_success_rate, global_rate).clip(0, 1).to_numpy(float)
    career = (career_n * career_rate + 500.0 * global_rate) / (career_n + 500.0)
    season_n = _numeric(frame.get("v14_season_pitcher_n", 0.0)).clip(lower=0).to_numpy(float)
    season_rate = _numeric(
        frame.get("v28_success_smooth_80", career_rate), global_rate
    ).clip(0, 1).to_numpy(float)
    weight = 0.55 * season_n / (season_n + 150.0)
    return np.clip((1.0 - weight) * career + weight * season_rate, 0.03, 0.97)


def select_v30_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop redundant V14 posterior grids while preserving explicit V28/V30 signals."""
    keep = []
    for column in frame.columns:
        if not column.startswith("v14_"):
            keep.append(column)
            continue
        if column in _V14_KEEP_EXACT or column.endswith(_V14_KEEP_SUFFIXES):
            keep.append(column)
    return frame[keep].copy()


def ensure_v30_schema(
    frame: pd.DataFrame, feature_columns: list[str], cat_columns: list[str]
) -> pd.DataFrame:
    out = frame.reindex(columns=feature_columns).copy()
    for column in cat_columns:
        if column in out:
            out[column] = out[column].fillna("?").astype(str)
    return out
