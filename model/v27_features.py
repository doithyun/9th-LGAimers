"""Row-local V27 features with strictly prior-season Trackman summaries."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ID = "row_id"
TARGET = "control_success"
GROUPS = ("fastball", "breaking", "offspeed", "other")
MECHANICS = (
    "rel_speed", "spin_rate", "induced_vert_break", "horz_break",
    "extension", "rel_height", "rel_side", "zone_speed",
)
RELEASE = ("extension", "rel_height", "rel_side")
CAT_COLUMNS = (
    "top_bottom", "game_type", "base_state", "pitcher_id", "batter_id",
    "pitcher_hand", "batter_hand", "pitcher_team_id", "batter_team_id",
    "v27_count_state", "v27_hand_matchup", "v27_inning_bucket",
    "v27_pressure_bucket",
)


def normalise_id(value) -> str:
    if pd.isna(value):
        return "?"
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def normalise_group(series: pd.Series) -> np.ndarray:
    value = series.astype(str).str.lower().str.strip()
    return np.select(
        [
            value.str.contains("fast", na=False),
            value.str.contains("break", na=False),
            value.str.contains("off", na=False),
        ],
        ["fastball", "breaking", "offspeed"],
        default="other",
    )


def load_aligned_context(data_dir: Path, aligned_path: Path) -> pd.DataFrame:
    usecols = [ID, "season", "pitcher_id", TARGET, "pitch_type_group", *MECHANICS]
    aligned = pd.read_csv(aligned_path, usecols=usecols, low_memory=False)
    context = pd.read_csv(
        data_dir / "train.csv", encoding="utf-8-sig",
        usecols=[ID, "balls_before", "strikes_before", "batter_hand"],
        low_memory=False,
    )
    aligned = aligned.merge(context, on=ID, how="left", validate="one_to_one")
    aligned["pitcher_id"] = aligned.pitcher_id.map(normalise_id)
    aligned["pitch_type_group"] = normalise_group(aligned.pitch_type_group)
    aligned["season"] = pd.to_numeric(aligned.season, errors="coerce").astype("Int16")
    aligned[TARGET] = pd.to_numeric(aligned[TARGET], errors="coerce")
    for column in MECHANICS:
        aligned[column] = pd.to_numeric(aligned[column], errors="coerce").astype(np.float32)
    return aligned


def _safe_moments(sum_values, sum_squares, counts, fallback_mean, fallback_std, smoothing):
    mean = (sum_values + smoothing * fallback_mean) / (counts + smoothing)
    second = (sum_squares + smoothing * (fallback_std**2 + fallback_mean**2)) / (
        counts + smoothing
    )
    std = np.sqrt(np.maximum(second - mean**2, 1e-6))
    return mean, std


def build_trackman_state(aligned: pd.DataFrame, source_season: int) -> dict[str, np.ndarray]:
    source = aligned.loc[aligned.season.eq(source_season)].copy()
    if source.empty:
        raise ValueError(f"No aligned Trackman rows for source season {source_season}")
    pitcher_ids = np.asarray(sorted(source.pitcher_id.unique()), dtype=np.str_)
    pitcher_lookup = {value: i for i, value in enumerate(pitcher_ids)}
    hand_values = source.batter_hand.map(normalise_id)
    hand_keys = np.asarray(sorted(hand_values.unique()), dtype=np.str_)
    hand_lookup = {value: i for i, value in enumerate(hand_keys)}
    group_lookup = {value: i for i, value in enumerate(GROUPS)}

    p = source.pitcher_id.map(pitcher_lookup).to_numpy(np.int32)
    g = source.pitch_type_group.map(group_lookup).to_numpy(np.int16)
    h = hand_values.map(hand_lookup).to_numpy(np.int16)
    balls = pd.to_numeric(source.balls_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    strikes = pd.to_numeric(source.strikes_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    valid_count = (balls >= 0) & (balls <= 3) & (strikes >= 0) & (strikes <= 2)
    count = np.clip(balls * 3 + strikes, 0, 11).astype(np.int16)
    shape = (len(pitcher_ids), len(GROUPS))
    pitcher_counts = np.zeros(shape, np.float64)
    count_counts = np.zeros((len(pitcher_ids), 12, len(GROUPS)), np.float64)
    detail_counts = np.zeros((len(pitcher_ids), 12, len(hand_keys), len(GROUPS)), np.float64)
    success = np.zeros(shape, np.float64)
    np.add.at(pitcher_counts, (p, g), 1.0)
    np.add.at(count_counts, (p[valid_count], count[valid_count], g[valid_count]), 1.0)
    np.add.at(detail_counts, (p[valid_count], count[valid_count], h[valid_count], g[valid_count]), 1.0)
    y = source[TARGET].fillna(0).to_numpy(np.float64)
    np.add.at(success, (p, g), y)

    values = source[list(MECHANICS)].to_numpy(np.float64)
    valid_values = np.isfinite(values)
    mechanics_count = np.zeros((*shape, len(MECHANICS)), np.float64)
    mechanics_sum = np.zeros_like(mechanics_count)
    mechanics_sq = np.zeros_like(mechanics_count)
    for m in range(len(MECHANICS)):
        valid = valid_values[:, m]
        np.add.at(mechanics_count[..., m], (p[valid], g[valid]), 1.0)
        np.add.at(mechanics_sum[..., m], (p[valid], g[valid]), values[valid, m])
        np.add.at(mechanics_sq[..., m], (p[valid], g[valid]), values[valid, m] ** 2)

    global_count = mechanics_count.sum(axis=0)
    global_sum = mechanics_sum.sum(axis=0)
    global_sq = mechanics_sq.sum(axis=0)
    global_mean = global_sum / np.maximum(global_count, 1.0)
    global_std = np.sqrt(np.maximum(global_sq / np.maximum(global_count, 1.0) - global_mean**2, 1e-6))
    base_mean, base_std = _safe_moments(
        mechanics_sum, mechanics_sq, mechanics_count,
        global_mean[None, ...], global_std[None, ...], 80.0,
    )

    release_index = [MECHANICS.index(column) for column in RELEASE]
    detail_shape = (len(pitcher_ids), 12, len(hand_keys), len(GROUPS), len(RELEASE))
    detail_release_count = np.zeros(detail_shape, np.float64)
    detail_release_sum = np.zeros(detail_shape, np.float64)
    detail_release_sq = np.zeros(detail_shape, np.float64)
    for r, m in enumerate(release_index):
        valid = valid_count & valid_values[:, m]
        index = (p[valid], count[valid], h[valid], g[valid], np.full(valid.sum(), r))
        np.add.at(detail_release_count, index, 1.0)
        np.add.at(detail_release_sum, index, values[valid, m])
        np.add.at(detail_release_sq, index, values[valid, m] ** 2)

    global_type_counts = pitcher_counts.sum(axis=0)
    global_mix = (global_type_counts + 1.0) / (global_type_counts.sum() + len(GROUPS))
    global_success = success.sum(axis=0)
    global_type_rate = global_success / np.maximum(global_type_counts, 1.0)
    global_control = float(global_success.sum() / global_type_counts.sum())
    type_control = (success + 400.0 * global_type_rate) / (pitcher_counts + 400.0)
    pitcher_n = pitcher_counts.sum(axis=1)
    overall_control = (success.sum(axis=1) + 400.0 * global_control) / (pitcher_n + 400.0)
    return {
        "source_season": np.asarray([source_season], np.int16),
        "pitcher_ids": pitcher_ids,
        "hand_keys": hand_keys,
        "global_mix": global_mix,
        "pitcher_counts": pitcher_counts,
        "count_counts": count_counts,
        "detail_counts": detail_counts,
        "type_control": type_control,
        "overall_control": overall_control,
        "base_mechanics_mean": base_mean,
        "base_mechanics_std": base_std,
        "detail_release_count": detail_release_count,
        "detail_release_sum": detail_release_sum,
        "detail_release_sq": detail_release_sq,
    }


def save_trackman_state(path: Path, state: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **state)


def load_trackman_state(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        return {key: loaded[key] for key in loaded.files}


def _official_mix(rows: pd.DataFrame, global_mix: np.ndarray) -> np.ndarray:
    first = np.column_stack([
        pd.to_numeric(rows.asof_pitcher_fastball_rate, errors="coerce"),
        pd.to_numeric(rows.asof_pitcher_breaking_rate, errors="coerce"),
        pd.to_numeric(rows.asof_pitcher_offspeed_rate, errors="coerce"),
    ]).astype(np.float64)
    other = 1.0 - np.nansum(first, axis=1)
    output = np.column_stack([first, np.clip(other, 0, 1)])
    missing = ~np.isfinite(first).any(axis=1)
    output = np.nan_to_num(output, nan=0.0)
    output[missing] = global_mix
    bad = output.sum(axis=1) <= 1e-8
    output[bad] = global_mix
    return output / output.sum(axis=1, keepdims=True)


def transform_trackman(rows: pd.DataFrame, state: dict[str, np.ndarray]) -> pd.DataFrame:
    n_rows = len(rows)
    lookup = {value: i for i, value in enumerate(state["pitcher_ids"].astype(str).tolist())}
    pitcher = rows.pitcher_id.map(normalise_id)
    positions = pitcher.map(lookup).fillna(-1).to_numpy(np.int32)
    matched = positions >= 0
    safe_p = np.maximum(positions, 0)
    hand_lookup = {value: i for i, value in enumerate(state["hand_keys"].astype(str).tolist())}
    hand = rows.batter_hand.map(normalise_id)
    hand_positions = hand.map(hand_lookup).fillna(-1).to_numpy(np.int16)
    valid_hand = hand_positions >= 0
    safe_h = np.maximum(hand_positions, 0)
    balls = pd.to_numeric(rows.balls_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    strikes = pd.to_numeric(rows.strikes_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    valid_count = (balls >= 0) & (balls <= 3) & (strikes >= 0) & (strikes <= 2)
    count_positions = np.clip(balls * 3 + strikes, 0, 11).astype(np.int16)

    global_mix = state["global_mix"]
    official = _official_mix(rows, global_mix)
    pcounts = state["pitcher_counts"][safe_p]
    pn = pcounts.sum(axis=1)
    pprob = (pcounts + 300.0 * global_mix) / (pn[:, None] + 300.0)
    ccounts = state["count_counts"][safe_p, count_positions]
    ccounts[~valid_count] = 0
    cn = ccounts.sum(axis=1)
    cprob = (ccounts + 160.0 * pprob) / (cn[:, None] + 160.0)
    dcounts = state["detail_counts"][safe_p, count_positions, safe_h]
    dcounts[~(valid_count & valid_hand)] = 0
    dn = dcounts.sum(axis=1)
    dprob = (dcounts + 40.0 * cprob) / (dn[:, None] + 40.0)
    ratio = np.clip(dprob / np.clip(pprob, 1e-4, None), 0.45, 2.20)
    contextual = official * ratio
    contextual /= contextual.sum(axis=1, keepdims=True)
    contextual[~matched] = official[~matched]

    reliability = matched * (pn / (pn + 300.0)) * (dn / (dn + 40.0))
    output: dict[str, np.ndarray] = {
        "tm_available": matched.astype(np.float32),
        "tm_pitcher_n_log": np.log1p(pn) * matched,
        "tm_context_n_log": np.log1p(dn) * matched,
        "tm_context_reliability": reliability,
        "tm_pitch_entropy": -np.sum(contextual * np.log(np.clip(contextual, 1e-8, 1)), axis=1),
        "tm_pitch_max": contextual.max(axis=1),
    }
    for i, group in enumerate(GROUPS):
        output[f"tm_pitch_{group}"] = contextual[:, i]
        output[f"tm_pitch_delta_{group}"] = contextual[:, i] - official[:, i]

    type_control = state["type_control"][safe_p]
    overall = state["overall_control"][safe_p]
    official_control = np.sum(official * type_control, axis=1)
    contextual_control = np.sum(contextual * type_control, axis=1)
    output["tm_official_expected_control"] = np.where(matched, official_control, np.nan)
    output["tm_context_expected_control"] = np.where(matched, contextual_control, np.nan)
    output["tm_type_control_spread"] = np.where(matched, type_control.max(axis=1)-type_control.min(axis=1), np.nan)
    output["tm_type_control_delta"] = np.where(matched, contextual_control-overall, 0.0)

    base_mean = state["base_mechanics_mean"][safe_p]
    base_std = state["base_mechanics_std"][safe_p]
    expected_mean = np.sum(contextual[..., None] * base_mean, axis=1)
    expected_std = np.sum(contextual[..., None] * base_std, axis=1)
    for m, metric in enumerate(MECHANICS):
        output[f"tm_expected_{metric}_mean"] = np.where(matched, expected_mean[:, m], np.nan)
        output[f"tm_expected_{metric}_std"] = np.where(matched, expected_std[:, m], np.nan)

    release_indices = [MECHANICS.index(column) for column in RELEASE]
    detail_count = state["detail_release_count"][safe_p, count_positions, safe_h]
    detail_sum = state["detail_release_sum"][safe_p, count_positions, safe_h]
    detail_sq = state["detail_release_sq"][safe_p, count_positions, safe_h]
    detail_count[~(valid_count & valid_hand)] = 0
    for r, metric in enumerate(RELEASE):
        fallback_mean = base_mean[:, :, release_indices[r]]
        fallback_std = base_std[:, :, release_indices[r]]
        count_r = detail_count[:, :, r]
        mean_r = (detail_sum[:, :, r] + 60.0*fallback_mean)/(count_r+60.0)
        second_r = (detail_sq[:, :, r] + 60.0*(fallback_std**2+fallback_mean**2))/(count_r+60.0)
        std_r = np.sqrt(np.maximum(second_r-mean_r**2, 1e-6))
        shift = np.sum(contextual*np.clip(np.abs(mean_r-fallback_mean)/np.maximum(fallback_std,1e-3),0,4),axis=1)
        ratio_std = np.sum(contextual*np.clip(std_r/np.maximum(fallback_std,1e-3),0.25,4),axis=1)
        output[f"tm_context_{metric}_shift_z"] = np.where(matched, shift, np.nan)
        output[f"tm_context_{metric}_std_ratio"] = np.where(matched, ratio_std, np.nan)
    return pd.DataFrame(output, index=rows.index).astype(np.float32)


def build_row_features(rows: pd.DataFrame, state: dict[str, np.ndarray]) -> pd.DataFrame:
    excluded = {ID, TARGET}
    output = rows[[column for column in rows.columns if column not in excluded]].copy()
    output["v27_count_state"] = output.balls_before.astype(str) + "_" + output.strikes_before.astype(str)
    output["v27_hand_matchup"] = output.pitcher_hand.astype(str) + "_" + output.batter_hand.astype(str)
    output["v27_inning_bucket"] = pd.cut(
        pd.to_numeric(output.inning, errors="coerce"), [0,2,5,7,20], labels=False, include_lowest=True
    ).fillna(-1).astype(int).astype(str)
    li = pd.to_numeric(output.li, errors="coerce").fillna(1.0)
    runners = pd.to_numeric(output.num_runners_on, errors="coerce").fillna(0)
    output["v27_pressure_bucket"] = np.select(
        [li.ge(2.0) | runners.ge(2), li.ge(1.2) | runners.ge(1)], ["high", "medium"], default="low"
    )
    for column in CAT_COLUMNS:
        output[column] = output[column].map(normalise_id).astype(str)
    for source in ("asof_pitcher_n", "asof_batter_n", "asof_pitcher_pitchmix_n"):
        values = pd.to_numeric(output[source], errors="coerce").fillna(0).clip(lower=0)
        output[f"v27_log_{source}"] = np.log1p(values).astype(np.float32)
    career = pd.to_numeric(output.asof_pitcher_success_rate, errors="coerce")
    prev1 = pd.to_numeric(output.asof_pitcher_prev1_game_success_rate, errors="coerce")
    prev3 = pd.to_numeric(output.asof_pitcher_prev3_game_success_rate, errors="coerce")
    prev5 = pd.to_numeric(output.asof_pitcher_prev5_game_success_rate, errors="coerce")
    output["v27_recent_success"] = (0.15*prev1 + 0.30*prev3 + 0.55*prev5).astype(np.float32)
    output["v27_recent_vs_career"] = (output.v27_recent_success-career).astype(np.float32)
    output["v27_form_acceleration"] = (prev1-prev5).astype(np.float32)
    output["v27_three_ball"] = output.balls_before.eq(3).astype(np.int8)
    output["v27_two_strike"] = output.strikes_before.eq(2).astype(np.int8)
    output["v27_full_count"] = (output.v27_three_ball & output.v27_two_strike).astype(np.int8)
    trackman = transform_trackman(rows, state)
    return pd.concat([output, trackman], axis=1)


def ensure_feature_schema(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    output = frame.reindex(columns=feature_columns).copy()
    for column in CAT_COLUMNS:
        if column in output:
            output[column] = output[column].fillna("?").astype(str)
    return output
