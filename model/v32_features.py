"""V32 expected pitch-type control features.

The state is fitted only from seasons earlier than ``target_year``.  At
inference each row is transformed independently:

    P(control) = sum_type P(type | pre-pitch context) * P(control | type, context)

Actual Trackman pitch type or mechanics from the target season are never read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from v27_features import ID, MECHANICS, TARGET, normalise_group, normalise_id
from v28_features import add_v28_shift_features


GROUPS = ("fastball", "breaking", "offspeed", "other")
RELEASE = ("extension", "rel_height", "rel_side")
V32_CAT_COLUMNS = (
    "top_bottom", "game_type", "base_state", "pitcher_id", "batter_id",
    "pitcher_hand", "batter_hand", "pitcher_team_id", "batter_team_id",
    "v32_count_state", "v32_hand_matchup", "v32_inning_bucket",
    "v32_pressure_bucket", "v28_experience_bucket",
    "v28_improvement_bucket", "v32_expected_pitch",
    "v32_mix_regime", "v32_recent_form_bucket",
)


def _number(values, fallback=0.0):
    if isinstance(values, pd.Series):
        return pd.to_numeric(values, errors="coerce").fillna(fallback)
    return pd.Series(values).pipe(pd.to_numeric, errors="coerce").fillna(fallback)


def _logit(values):
    values = np.clip(np.asarray(values, np.float64), 0.02, 0.98)
    return np.log(values / (1.0 - values))


def _sigmoid(values):
    values = np.clip(np.asarray(values, np.float64), -12.0, 12.0)
    return 1.0 / (1.0 + np.exp(-values))


def _pressure(frame: pd.DataFrame) -> np.ndarray:
    li = pd.to_numeric(frame.get("li", 1.0), errors="coerce").fillna(1.0).to_numpy(float)
    runners = pd.to_numeric(
        frame.get("num_runners_on", 0), errors="coerce"
    ).fillna(0).to_numpy(float)
    return np.select(
        [(li >= 2.0) | (runners >= 2), (li >= 1.2) | (runners >= 1)],
        [2, 1],
        default=0,
    ).astype(np.int16)


def load_v32_aligned(data_dir: Path, aligned_path: Path) -> pd.DataFrame:
    usecols = [ID, "season", "pitcher_id", TARGET, "pitch_type_group", *MECHANICS]
    aligned = pd.read_csv(aligned_path, usecols=usecols, low_memory=False)
    context_columns = [
        ID, "game_month", "inning", "balls_before", "strikes_before",
        "outs_before", "batter_hand", "num_runners_on", "base_state", "li",
    ]
    context = pd.read_csv(
        data_dir / "train.csv", encoding="utf-8-sig",
        usecols=context_columns, low_memory=False,
    )
    context["_v32_order"] = np.arange(len(context), dtype=np.int64)
    aligned = aligned.merge(context, on=ID, how="left", validate="one_to_one")
    if aligned._v32_order.isna().any():
        raise RuntimeError("Aligned Trackman rows are missing official context")
    aligned["pitcher_id"] = aligned.pitcher_id.map(normalise_id)
    aligned["batter_hand"] = aligned.batter_hand.map(normalise_id)
    aligned["pitch_type_group"] = normalise_group(aligned.pitch_type_group)
    aligned["season"] = pd.to_numeric(aligned.season, errors="coerce").astype(np.int16)
    aligned[TARGET] = pd.to_numeric(aligned[TARGET], errors="coerce").astype(np.float32)
    for column in MECHANICS:
        aligned[column] = pd.to_numeric(aligned[column], errors="coerce").astype(np.float32)
    return aligned


def _moments(sum_values, sum_squares, counts, fallback_mean, fallback_std, strength):
    mean = (sum_values + strength * fallback_mean) / (counts + strength)
    second = (
        sum_squares + strength * (fallback_std**2 + fallback_mean**2)
    ) / (counts + strength)
    std = np.sqrt(np.maximum(second - mean**2, 1e-6))
    return mean, std


def _add_type_counts(target, pitcher, group, weights):
    np.add.at(target, (pitcher, group), weights)


def _type_moments(frame, pitcher, group, n_pitchers, weights=None):
    shape = (n_pitchers, len(GROUPS), len(MECHANICS))
    counts = np.zeros(shape, np.float64)
    sums = np.zeros(shape, np.float64)
    squares = np.zeros(shape, np.float64)
    values = frame[list(MECHANICS)].to_numpy(np.float64)
    if weights is None:
        weights = np.ones(len(frame), np.float64)
    for metric in range(len(MECHANICS)):
        valid = np.isfinite(values[:, metric])
        index = (pitcher[valid], group[valid], np.full(valid.sum(), metric))
        metric_weight = weights[valid]
        np.add.at(counts, index, metric_weight)
        np.add.at(sums, index, metric_weight * values[valid, metric])
        np.add.at(squares, index, metric_weight * values[valid, metric] ** 2)
    return counts, sums, squares


def build_v32_state(aligned: pd.DataFrame, target_year: int) -> dict[str, np.ndarray]:
    history = aligned.loc[aligned.season.lt(target_year)].copy()
    if history.empty:
        raise ValueError(f"No aligned Trackman history before {target_year}")
    pitcher_ids = np.asarray(sorted(history.pitcher_id.unique()), dtype=np.str_)
    hand_keys = np.asarray(sorted(history.batter_hand.unique()), dtype=np.str_)
    pitcher_lookup = {value: i for i, value in enumerate(pitcher_ids)}
    hand_lookup = {value: i for i, value in enumerate(hand_keys)}
    group_lookup = {value: i for i, value in enumerate(GROUPS)}

    p = history.pitcher_id.map(pitcher_lookup).to_numpy(np.int32)
    g = history.pitch_type_group.map(group_lookup).to_numpy(np.int16)
    h = history.batter_hand.map(hand_lookup).fillna(-1).to_numpy(np.int16)
    balls = pd.to_numeric(history.balls_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    strikes = pd.to_numeric(history.strikes_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    valid_count = (balls >= 0) & (balls <= 3) & (strikes >= 0) & (strikes <= 2)
    count = np.clip(balls * 3 + strikes, 0, 11).astype(np.int16)
    pressure = _pressure(history)
    inning_value = pd.to_numeric(history.inning, errors="coerce").fillna(1).to_numpy(np.int16)
    inning_bucket = np.select(
        [inning_value <= 3, inning_value <= 6], [0, 1], default=2
    ).astype(np.int16)
    outs = pd.to_numeric(history.outs_before, errors="coerce").fillna(0).clip(0, 2).to_numpy(np.int16)
    y = history[TARGET].fillna(0).to_numpy(np.float64)
    gap = target_year - 1 - history.season.to_numpy(np.int16)
    weights = np.maximum(0.06, np.power(0.58, np.maximum(gap, 0))).astype(np.float64)

    n_pitchers = len(pitcher_ids)
    n_hands = len(hand_keys)
    type_shape = (n_pitchers, len(GROUPS))
    pitcher_count = np.zeros(type_shape, np.float64)
    pitcher_success = np.zeros(type_shape, np.float64)
    count_count = np.zeros((n_pitchers, 12, len(GROUPS)), np.float64)
    count_success = np.zeros_like(count_count)
    detail_count = np.zeros((n_pitchers, 12, n_hands, len(GROUPS)), np.float64)
    detail_success = np.zeros_like(detail_count)
    pressure_count = np.zeros((n_pitchers, 12, 3, len(GROUPS)), np.float64)
    pressure_success = np.zeros_like(pressure_count)
    inning_count = np.zeros((n_pitchers, 12, 3, len(GROUPS)), np.float64)
    inning_success = np.zeros_like(inning_count)
    outs_count = np.zeros((n_pitchers, 12, 3, len(GROUPS)), np.float64)
    outs_success = np.zeros_like(outs_count)
    _add_type_counts(pitcher_count, p, g, weights)
    _add_type_counts(pitcher_success, p, g, weights * y)
    valid_detail = valid_count & (h >= 0)
    np.add.at(count_count, (p[valid_count], count[valid_count], g[valid_count]), weights[valid_count])
    np.add.at(count_success, (p[valid_count], count[valid_count], g[valid_count]), weights[valid_count] * y[valid_count])
    np.add.at(detail_count, (p[valid_detail], count[valid_detail], h[valid_detail], g[valid_detail]), weights[valid_detail])
    np.add.at(detail_success, (p[valid_detail], count[valid_detail], h[valid_detail], g[valid_detail]), weights[valid_detail] * y[valid_detail])
    np.add.at(pressure_count, (p[valid_count], count[valid_count], pressure[valid_count], g[valid_count]), weights[valid_count])
    np.add.at(pressure_success, (p[valid_count], count[valid_count], pressure[valid_count], g[valid_count]), weights[valid_count] * y[valid_count])
    np.add.at(inning_count, (p[valid_count], count[valid_count], inning_bucket[valid_count], g[valid_count]), weights[valid_count])
    np.add.at(inning_success, (p[valid_count], count[valid_count], inning_bucket[valid_count], g[valid_count]), weights[valid_count] * y[valid_count])
    np.add.at(outs_count, (p[valid_count], count[valid_count], outs[valid_count], g[valid_count]), weights[valid_count])
    np.add.at(outs_success, (p[valid_count], count[valid_count], outs[valid_count], g[valid_count]), weights[valid_count] * y[valid_count])

    global_type_count = pitcher_count.sum(axis=0)
    global_type_success = pitcher_success.sum(axis=0)
    global_control = float(global_type_success.sum() / np.maximum(global_type_count.sum(), 1.0))
    global_mix = (global_type_count + 2.0) / (global_type_count.sum() + 2.0 * len(GROUPS))
    global_type_rate = (global_type_success + 350.0 * global_control) / (global_type_count + 350.0)
    global_count_count = count_count.sum(axis=0)
    global_count_success = count_success.sum(axis=0)
    global_count_rate = (
        global_count_success + 500.0 * global_type_rate[None, :]
    ) / (global_count_count + 500.0)

    pitcher_n = pitcher_count.sum(axis=1)
    pitcher_total_success = pitcher_success.sum(axis=1)
    pitcher_overall_rate = (
        pitcher_total_success + 400.0 * global_control
    ) / (pitcher_n + 400.0)
    pitcher_type_rate = (
        pitcher_success + 240.0 * global_type_rate[None, :]
    ) / (pitcher_count + 240.0)
    count_prior = 0.70 * pitcher_type_rate[:, None, :] + 0.30 * global_count_rate[None, :, :]
    pitcher_count_rate = (count_success + 110.0 * count_prior) / (count_count + 110.0)
    detail_rate = (
        detail_success + 50.0 * pitcher_count_rate[:, :, None, :]
    ) / (detail_count + 50.0)
    pressure_rate = (
        pressure_success + 70.0 * pitcher_count_rate[:, :, None, :]
    ) / (pressure_count + 70.0)
    inning_rate = (
        inning_success + 80.0 * pitcher_count_rate[:, :, None, :]
    ) / (inning_count + 80.0)
    outs_rate = (
        outs_success + 70.0 * pitcher_count_rate[:, :, None, :]
    ) / (outs_count + 70.0)

    mechanic_count, mechanic_sum, mechanic_sq = _type_moments(
        history, p, g, n_pitchers, weights
    )
    global_mechanic_count = mechanic_count.sum(axis=0)
    global_mechanic_sum = mechanic_sum.sum(axis=0)
    global_mechanic_sq = mechanic_sq.sum(axis=0)
    global_mechanic_mean = global_mechanic_sum / np.maximum(global_mechanic_count, 1.0)
    global_mechanic_std = np.sqrt(np.maximum(
        global_mechanic_sq / np.maximum(global_mechanic_count, 1.0)
        - global_mechanic_mean**2,
        1e-6,
    ))
    mechanic_mean, mechanic_std = _moments(
        mechanic_sum, mechanic_sq, mechanic_count,
        global_mechanic_mean[None, ...], global_mechanic_std[None, ...], 100.0,
    )

    latest_season = history.groupby("pitcher_id", observed=True).season.max()
    latest = history.merge(
        latest_season.rename("_latest_season"),
        left_on="pitcher_id", right_index=True, how="left", validate="many_to_one",
    )
    latest = latest.loc[latest.season.eq(latest._latest_season)].sort_values(
        ["pitcher_id", "_v32_order"], kind="stable"
    )
    recent200 = latest.groupby("pitcher_id", sort=False, observed=True).tail(200)
    recent60 = latest.groupby("pitcher_id", sort=False, observed=True).tail(60)

    def recent_arrays(frame, control_strength, mix_strength, mechanic_strength):
        rp = frame.pitcher_id.map(pitcher_lookup).to_numpy(np.int32)
        rg = frame.pitch_type_group.map(group_lookup).to_numpy(np.int16)
        ry = frame[TARGET].fillna(0).to_numpy(np.float64)
        rcount = np.zeros(type_shape, np.float64)
        rsuccess = np.zeros(type_shape, np.float64)
        _add_type_counts(rcount, rp, rg, np.ones(len(frame), np.float64))
        _add_type_counts(rsuccess, rp, rg, ry)
        rrate = (rsuccess + control_strength * pitcher_type_rate) / (rcount + control_strength)
        rn = rcount.sum(axis=1)
        rmix = (rcount + mix_strength * ((pitcher_count + 1.0) / (pitcher_n[:, None] + len(GROUPS)))) / (rn[:, None] + mix_strength)
        mc, ms, mss = _type_moments(frame, rp, rg, n_pitchers)
        rmean, rstd = _moments(
            ms, mss, mc, mechanic_mean, mechanic_std, mechanic_strength
        )
        return rcount, rrate, rmix, rmean, rstd

    recent200_count, recent200_rate, recent200_mix, recent200_mean, recent200_std = recent_arrays(
        recent200, 90.0, 120.0, 50.0
    )
    recent60_count, recent60_rate, recent60_mix, recent60_mean, recent60_std = recent_arrays(
        recent60, 130.0, 160.0, 80.0
    )

    last_season_values = np.full(n_pitchers, target_year - 1, np.int16)
    for pitcher_id, source_year in latest_season.items():
        last_season_values[pitcher_lookup[pitcher_id]] = int(source_year)

    state = {
        "version": np.asarray([32], np.int16),
        "target_year": np.asarray([target_year], np.int16),
        "pitcher_ids": pitcher_ids,
        "hand_keys": hand_keys,
        "global_mix": global_mix,
        "global_type_rate": global_type_rate,
        "global_count_rate": global_count_rate,
        "global_control": np.asarray([global_control], np.float64),
        "pitcher_count": pitcher_count,
        "pitcher_overall_rate": pitcher_overall_rate,
        "pitcher_type_rate": pitcher_type_rate,
        "count_count": count_count,
        "pitcher_count_rate": pitcher_count_rate,
        "detail_count": detail_count,
        "detail_rate": detail_rate,
        "pressure_count": pressure_count,
        "pressure_rate": pressure_rate,
        "inning_count": inning_count,
        "inning_rate": inning_rate,
        "outs_count": outs_count,
        "outs_rate": outs_rate,
        "mechanic_mean": mechanic_mean,
        "mechanic_std": mechanic_std,
        "recent200_count": recent200_count,
        "recent200_rate": recent200_rate,
        "recent200_mix": recent200_mix,
        "recent200_mean": recent200_mean,
        "recent200_std": recent200_std,
        "recent60_count": recent60_count,
        "recent60_rate": recent60_rate,
        "recent60_mix": recent60_mix,
        "recent60_mean": recent60_mean,
        "recent60_std": recent60_std,
        "last_season": last_season_values,
    }
    return {key: value.astype(np.float32) if isinstance(value, np.ndarray) and value.dtype == np.float64 else value for key, value in state.items()}


def save_v32_state(path: Path, state: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **state)


def load_v32_state(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        state = {key: loaded[key] for key in loaded.files}
    if int(state["version"][0]) != 32:
        raise ValueError("Invalid V32 Trackman state")
    return state


def _official_mix(rows: pd.DataFrame, global_mix: np.ndarray) -> np.ndarray:
    first = np.column_stack([
        pd.to_numeric(rows.asof_pitcher_fastball_rate, errors="coerce"),
        pd.to_numeric(rows.asof_pitcher_breaking_rate, errors="coerce"),
        pd.to_numeric(rows.asof_pitcher_offspeed_rate, errors="coerce"),
    ]).astype(np.float64)
    other = np.clip(1.0 - np.nansum(first, axis=1), 0.0, 1.0)
    output = np.column_stack([first, other])
    missing = ~np.isfinite(first).any(axis=1)
    output = np.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
    output[missing] = global_mix
    bad = output.sum(axis=1) <= 1e-8
    output[bad] = global_mix
    return output / output.sum(axis=1, keepdims=True)


def _row_anchor(rows: pd.DataFrame, global_control: float) -> np.ndarray:
    career_n = pd.to_numeric(rows.asof_pitcher_n, errors="coerce").fillna(0).clip(lower=0).to_numpy(float)
    career_rate = pd.to_numeric(rows.asof_pitcher_success_rate, errors="coerce").fillna(global_control).clip(0.01, 0.99).to_numpy(float)
    career = (career_n * career_rate + 450.0 * global_control) / (career_n + 450.0)
    if "v28_success_smooth_80" not in rows:
        return career
    season_n = pd.to_numeric(rows.get("v14_season_pitcher_n", 0), errors="coerce").fillna(0).clip(lower=0).to_numpy(float)
    season_rate = pd.to_numeric(rows.v28_success_smooth_80, errors="coerce").fillna(pd.Series(career, index=rows.index)).clip(0.01, 0.99).to_numpy(float)
    season_weight = 0.55 * season_n / (season_n + 150.0)
    return (1.0 - season_weight) * career + season_weight * season_rate


def transform_v32(rows: pd.DataFrame, state: dict[str, np.ndarray]) -> pd.DataFrame:
    n_rows = len(rows)
    pitcher_lookup = {value: i for i, value in enumerate(state["pitcher_ids"].astype(str).tolist())}
    hand_lookup = {value: i for i, value in enumerate(state["hand_keys"].astype(str).tolist())}
    pitcher_position = rows.pitcher_id.map(normalise_id).map(pitcher_lookup).fillna(-1).to_numpy(np.int32)
    hand_position = rows.batter_hand.map(normalise_id).map(hand_lookup).fillna(-1).to_numpy(np.int16)
    matched = pitcher_position >= 0
    valid_hand = hand_position >= 0
    safe_p = np.maximum(pitcher_position, 0)
    safe_h = np.maximum(hand_position, 0)
    balls = pd.to_numeric(rows.balls_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    strikes = pd.to_numeric(rows.strikes_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    valid_count = (balls >= 0) & (balls <= 3) & (strikes >= 0) & (strikes <= 2)
    count_position = np.clip(balls * 3 + strikes, 0, 11).astype(np.int16)
    pressure_position = _pressure(rows)
    inning_value = pd.to_numeric(rows.inning, errors="coerce").fillna(1).to_numpy(np.int16)
    inning_position = np.select(
        [inning_value <= 3, inning_value <= 6], [0, 1], default=2
    ).astype(np.int16)
    outs_position = pd.to_numeric(rows.outs_before, errors="coerce").fillna(0).clip(0, 2).to_numpy(np.int16)

    global_mix = state["global_mix"].astype(np.float64)
    official = _official_mix(rows, global_mix)
    pcount = state["pitcher_count"][safe_p].astype(np.float64)
    pn = pcount.sum(axis=1)
    pmix = (pcount + 300.0 * global_mix) / (pn[:, None] + 300.0)
    ccount = state["count_count"][safe_p, count_position].astype(np.float64)
    ccount[~valid_count] = 0.0
    cn = ccount.sum(axis=1)
    cmix = (ccount + 150.0 * pmix) / (cn[:, None] + 150.0)
    dcount = state["detail_count"][safe_p, count_position, safe_h].astype(np.float64)
    dcount[~(valid_count & valid_hand)] = 0.0
    dn = dcount.sum(axis=1)
    dmix = (dcount + 45.0 * cmix) / (dn[:, None] + 45.0)
    qcount = state["pressure_count"][safe_p, count_position, pressure_position].astype(np.float64)
    qcount[~valid_count] = 0.0
    qn = qcount.sum(axis=1)
    qmix = (qcount + 65.0 * cmix) / (qn[:, None] + 65.0)
    icount = state["inning_count"][safe_p, count_position, inning_position].astype(np.float64)
    icount[~valid_count] = 0.0
    inn = icount.sum(axis=1)
    imix = (icount + 75.0 * cmix) / (inn[:, None] + 75.0)
    ocount = state["outs_count"][safe_p, count_position, outs_position].astype(np.float64)
    ocount[~valid_count] = 0.0
    outn = ocount.sum(axis=1)
    omix = (ocount + 65.0 * cmix) / (outn[:, None] + 65.0)
    drel = dn / (dn + 45.0)
    qrel = qn / (qn + 65.0)
    irel = inn / (inn + 75.0)
    orel = outn / (outn + 65.0)
    history_context = (
        cmix + drel[:, None] * dmix + qrel[:, None] * qmix
        + irel[:, None] * imix + orel[:, None] * omix
    ) / (1.0 + drel[:, None] + qrel[:, None] + irel[:, None] + orel[:, None])
    ratio = np.clip(history_context / np.clip(pmix, 1e-4, None), 0.45, 2.20)
    contextual_mix = official * ratio
    contextual_mix /= contextual_mix.sum(axis=1, keepdims=True)
    contextual_mix[~matched] = official[~matched]

    count_rate = state["pitcher_count_rate"][safe_p, count_position].astype(np.float64)
    detail_rate = state["detail_rate"][safe_p, count_position, safe_h].astype(np.float64)
    pressure_rate = state["pressure_rate"][safe_p, count_position, pressure_position].astype(np.float64)
    inning_rate = state["inning_rate"][safe_p, count_position, inning_position].astype(np.float64)
    outs_rate = state["outs_rate"][safe_p, count_position, outs_position].astype(np.float64)
    context_rate = (
        count_rate + drel[:, None] * detail_rate + qrel[:, None] * pressure_rate
        + irel[:, None] * inning_rate + orel[:, None] * outs_rate
    ) / (1.0 + drel[:, None] + qrel[:, None] + irel[:, None] + orel[:, None])
    context_rate[~matched] = state["global_count_rate"][count_position[~matched]]
    pitcher_overall = state["pitcher_overall_rate"][safe_p].astype(np.float64)
    pitcher_overall[~matched] = float(state["global_control"][0])
    base_anchor = _row_anchor(rows, float(state["global_control"][0]))
    type_delta = np.clip(_logit(context_rate) - _logit(pitcher_overall[:, None]), -0.75, 0.75)
    row_type_control = _sigmoid(_logit(base_anchor)[:, None] + type_delta)
    expected_control = np.sum(contextual_mix * row_type_control, axis=1)
    official_expected = np.sum(official * row_type_control, axis=1)

    recent200_rate = state["recent200_rate"][safe_p].astype(np.float64)
    recent200_n = state["recent200_count"][safe_p].sum(axis=1).astype(np.float64)
    recent_delta = np.clip(_logit(recent200_rate) - _logit(pitcher_overall[:, None]), -0.75, 0.75)
    recent_type_control = _sigmoid(_logit(base_anchor)[:, None] + recent_delta)
    recent_expected = np.sum(contextual_mix * recent_type_control, axis=1)
    recent_expected[~matched] = expected_control[~matched]
    recent60_rate = state["recent60_rate"][safe_p].astype(np.float64)
    recent60_delta = np.clip(_logit(recent60_rate) - _logit(pitcher_overall[:, None]), -0.75, 0.75)
    recent60_expected = np.sum(contextual_mix * _sigmoid(_logit(base_anchor)[:, None] + recent60_delta), axis=1)
    recent60_expected[~matched] = expected_control[~matched]

    output: dict[str, np.ndarray] = {
        "v32_tm_available": matched.astype(np.float32),
        "v32_pitcher_n_log": np.log1p(pn) * matched,
        "v32_context_n_log": np.log1p(dn + qn + inn + outn) * matched,
        "v32_recent200_n_log": np.log1p(recent200_n) * matched,
        "v32_context_reliability": matched * (pn / (pn + 300.0)) * ((dn + qn + inn + outn) / (dn + qn + inn + outn + 160.0)),
        "v32_mix_entropy": -np.sum(contextual_mix * np.log(np.clip(contextual_mix, 1e-8, 1.0)), axis=1),
        "v32_mix_max": contextual_mix.max(axis=1),
        "v32_expected_control": expected_control,
        "v32_official_expected_control": official_expected,
        "v32_expected_context_gain": expected_control - official_expected,
        "v32_recent200_expected_control": recent_expected,
        "v32_recent60_expected_control": recent60_expected,
        "v32_recent200_control_delta": recent_expected - expected_control,
        "v32_recent60_control_delta": recent60_expected - expected_control,
        "v32_type_control_spread": row_type_control.max(axis=1) - row_type_control.min(axis=1),
        "v32_expected_minus_anchor": expected_control - base_anchor,
        "v32_binomial_uncertainty": np.sum(
            contextual_mix**2 * row_type_control * (1.0 - row_type_control)
            / np.maximum(state["pitcher_count"][safe_p].astype(np.float64) + 80.0, 1.0),
            axis=1,
        ),
        "v32_source_gap": (
            int(state["target_year"][0]) - state["last_season"][safe_p]
        ) * matched,
    }
    for index, group in enumerate(GROUPS):
        output[f"v32_mix_{group}"] = contextual_mix[:, index]
        output[f"v32_mix_delta_{group}"] = contextual_mix[:, index] - official[:, index]
        output[f"v32_control_{group}"] = row_type_control[:, index]
        output[f"v32_control_delta_{group}"] = row_type_control[:, index] - base_anchor
        output[f"v32_recent_mix_delta_{group}"] = (
            state["recent200_mix"][safe_p, index].astype(np.float64) - pmix[:, index]
        ) * matched

    mechanic_mean = state["mechanic_mean"][safe_p].astype(np.float64)
    mechanic_std = state["mechanic_std"][safe_p].astype(np.float64)
    recent_mean = state["recent200_mean"][safe_p].astype(np.float64)
    recent_std = state["recent200_std"][safe_p].astype(np.float64)
    expected_mean = np.sum(contextual_mix[..., None] * mechanic_mean, axis=1)
    expected_std = np.sqrt(np.sum(contextual_mix[..., None] * mechanic_std**2, axis=1))
    recent_expected_mean = np.sum(contextual_mix[..., None] * recent_mean, axis=1)
    recent_expected_std = np.sqrt(np.sum(contextual_mix[..., None] * recent_std**2, axis=1))
    release_risk = np.zeros(n_rows, np.float64)
    for metric_index, metric in enumerate(MECHANICS):
        mean_shift = np.clip(
            (recent_expected_mean[:, metric_index] - expected_mean[:, metric_index])
            / np.maximum(expected_std[:, metric_index], 1e-3),
            -5.0, 5.0,
        )
        std_ratio = np.clip(
            recent_expected_std[:, metric_index] / np.maximum(expected_std[:, metric_index], 1e-3),
            0.25, 4.0,
        )
        output[f"v32_expected_{metric}_mean"] = np.where(matched, expected_mean[:, metric_index], np.nan)
        output[f"v32_expected_{metric}_std"] = np.where(matched, expected_std[:, metric_index], np.nan)
        output[f"v32_recent_{metric}_mean_shift_z"] = np.where(matched, mean_shift, np.nan)
        output[f"v32_recent_{metric}_std_ratio"] = np.where(matched, std_ratio, np.nan)
        if metric in RELEASE:
            release_risk += np.abs(mean_shift) + np.maximum(std_ratio - 1.0, 0.0)
    output["v32_recent_release_instability"] = np.where(matched, release_risk / (2.0 * len(RELEASE)), np.nan)

    result = pd.DataFrame(output, index=rows.index)
    context_reliability = result.v32_context_reliability.fillna(0).to_numpy(float)
    recent_reliability = recent200_n / (recent200_n + 120.0)
    result["v32_context_gain_reliable"] = (
        result.v32_expected_context_gain.to_numpy(float) * context_reliability
    ).astype(np.float32)
    result["v32_recent_mean_reversion"] = (
        -result.v32_recent200_control_delta.to_numpy(float) * recent_reliability * matched
    ).astype(np.float32)
    result["v32_breaking_context_value"] = (
        result.v32_mix_delta_breaking.to_numpy(float)
        * result.v32_control_delta_breaking.to_numpy(float)
    ).astype(np.float32)
    result["v32_fastball_context_value"] = (
        result.v32_mix_delta_fastball.to_numpy(float)
        * result.v32_control_delta_fastball.to_numpy(float)
    ).astype(np.float32)
    result["v32_release_pressure_risk"] = (
        result.v32_recent_release_instability.to_numpy(float)
        * (1.0 + 0.35 * pressure_position)
    ).astype(np.float32)
    expected_index = contextual_mix.argmax(axis=1)
    result["v32_expected_pitch"] = np.asarray(GROUPS, dtype=object)[expected_index]
    result["v32_mix_regime"] = np.select(
        [result.v32_mix_max.ge(0.72), result.v32_mix_entropy.ge(1.18)],
        ["concentrated", "diverse"],
        default="balanced",
    )
    result["v32_recent_form_bucket"] = pd.cut(
        result.v32_recent200_control_delta,
        [-np.inf, -0.02, -0.006, 0.006, 0.02, np.inf],
        labels=["down_large", "down", "stable", "up", "up_large"],
    ).astype(str)
    for column in result.columns:
        if column not in {"v32_expected_pitch", "v32_mix_regime", "v32_recent_form_bucket"}:
            result[column] = pd.to_numeric(result[column], errors="coerce").astype(np.float32)
    return result


def build_v32_row_features(rows: pd.DataFrame, state: dict[str, np.ndarray]) -> pd.DataFrame:
    shifted = add_v28_shift_features(rows)
    output = shifted[[column for column in shifted if column not in {ID, TARGET}]].copy()
    output["v32_count_state"] = output.balls_before.astype(str) + "_" + output.strikes_before.astype(str)
    output["v32_hand_matchup"] = output.pitcher_hand.astype(str) + "_" + output.batter_hand.astype(str)
    output["v32_inning_bucket"] = pd.cut(
        pd.to_numeric(output.inning, errors="coerce"),
        [0, 2, 5, 7, 20], labels=False, include_lowest=True,
    ).fillna(-1).astype(int).astype(str)
    pressure = _pressure(output)
    output["v32_pressure_bucket"] = np.asarray(["low", "medium", "high"], dtype=object)[pressure]
    for column in V32_CAT_COLUMNS:
        if column in output:
            output[column] = output[column].map(normalise_id).fillna("?").astype(str)
    for source in ("asof_pitcher_n", "asof_batter_n", "asof_pitcher_pitchmix_n"):
        values = pd.to_numeric(output[source], errors="coerce").fillna(0).clip(lower=0)
        output[f"v32_log_{source}"] = np.log1p(values).astype(np.float32)
    trackman = transform_v32(shifted, state)
    return pd.concat([output, trackman], axis=1)


def select_v32_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep compact V14/V28/V30 signals and replace legacy V27 Trackman columns."""
    from v30_features import select_v30_features

    output = select_v30_features(frame)
    legacy = [column for column in output if column.startswith("tm_")]
    return output.drop(columns=legacy, errors="ignore")


def ensure_v32_schema(frame: pd.DataFrame, columns: list[str], categories: list[str]) -> pd.DataFrame:
    output = frame.reindex(columns=columns).copy()
    for column in categories:
        if column in output:
            output[column] = output[column].fillna("?").astype(str)
    return output
