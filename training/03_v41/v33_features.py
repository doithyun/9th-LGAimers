"""V33 fine-pitch, failure-mode and handedness-normalised Trackman features.

All states use seasons strictly earlier than the target season.  Evaluation
rows are transformed independently and never contribute to a fitted state.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from v27_features import ID, TARGET, normalise_id


PITCH_TYPES = (
    "fourseam", "sinker", "cutter", "slider",
    "curve", "changeup", "splitter", "other",
)
OUTCOMES = ("success", "reverse", "middle", "ball", "strike")
BROAD_TYPES = ("fastball", "breaking", "offspeed", "other")
TYPE_TO_BROAD = np.asarray([0, 0, 0, 1, 1, 2, 2, 3], np.int16)
RAW_MECHANICS = (
    "rel_speed", "spin_rate", "induced_vert_break", "horz_break",
    "extension", "rel_height", "rel_side", "zone_speed",
)
MECHANICS = (
    "rel_speed", "spin_rate", "induced_vert_break", "arm_horz_break",
    "extension", "rel_height", "arm_rel_side", "zone_speed",
)
RELEASE = ("extension", "rel_height", "arm_rel_side")
V33_CAT_COLUMNS = (
    "v33_expected_pitch", "v33_expected_failure", "v33_role_bucket",
)


def _pitch_family(tagged: pd.Series, automatic: pd.Series) -> np.ndarray:
    tag = tagged.fillna("").astype(str).str.strip()
    auto = automatic.fillna("").astype(str).str.strip()
    invalid = tag.str.lower().isin(
        ["", "nan", "none", "undefined", "undefind", "unidentified", "other", "?"]
    )
    value = tag.where(~invalid, auto).str.lower()
    value = value.str.replace(" ", "", regex=False).str.replace("-", "", regex=False)
    return np.select(
        [
            value.str.contains("sinker|twoseam|2seam", regex=True),
            value.str.contains("cutter|cutfast", regex=True),
            value.str.contains("slider|sweeper|slurve", regex=True),
            value.str.contains("curve|knucklecurve", regex=True),
            value.str.contains("change", regex=True),
            value.str.contains("split|fork", regex=True),
            value.str.contains("fast|four|4seam", regex=True),
        ],
        ["sinker", "cutter", "slider", "curve", "changeup", "splitter", "fourseam"],
        default="other",
    )


def _hand_sign(series: pd.Series) -> np.ndarray:
    value = series.map(normalise_id).astype(str).str.lower()
    return np.where(value.isin(["2", "l", "left"]), -1.0, 1.0).astype(np.float32)


def _pressure(frame: pd.DataFrame) -> np.ndarray:
    li = pd.to_numeric(frame.get("li", 1.0), errors="coerce")
    if not isinstance(li, pd.Series):
        li = pd.Series(li, index=frame.index)
    li = li.fillna(1.0).to_numpy(float)
    runners = pd.to_numeric(frame.get("num_runners_on", 0), errors="coerce")
    if not isinstance(runners, pd.Series):
        runners = pd.Series(runners, index=frame.index)
    runners = runners.fillna(0).to_numpy(float)
    return np.select(
        [(li >= 2.0) | (runners >= 2), (li >= 1.2) | (runners >= 1)],
        [2, 1], default=0,
    ).astype(np.int16)


def _logit(values):
    values = np.clip(np.asarray(values, np.float64), 0.02, 0.98)
    return np.log(values / (1.0 - values))


def _sigmoid(values):
    values = np.clip(np.asarray(values, np.float64), -12.0, 12.0)
    return 1.0 / (1.0 + np.exp(-values))


def derive_auxiliary_labels(raw: pd.DataFrame) -> pd.DataFrame:
    group = raw.groupby("pitcher_id", sort=False, observed=True)
    next_n = group["asof_pitcher_n"].shift(-1)
    next_season = group["season"].shift(-1)
    step = next_season.eq(raw.season) & (next_n - raw.asof_pitcher_n).between(.99, 1.01)
    output = pd.DataFrame({ID: raw[ID].astype(str)})
    rate_columns = {
        "reverse": "asof_pitcher_reverse_rate",
        "middle": "asof_pitcher_middle_rate",
        "ball": "asof_pitcher_ball_rate",
        "strike": "asof_pitcher_strike_rate",
    }
    for name, column in rate_columns.items():
        next_rate = group[column].shift(-1)
        delta = next_n * next_rate - raw.asof_pitcher_n * raw[column]
        valid = step & delta.notna() & raw[column].notna() & next_rate.notna()
        output[f"aux_{name}"] = (delta > .5).astype(np.float32)
        output[f"aux_{name}_mask"] = valid.astype(np.float32)
    return output


def load_v33_aligned(
    data_dir: Path, aligned_path: Path, raw: pd.DataFrame | None = None
) -> pd.DataFrame:
    aligned = pd.read_csv(
        aligned_path,
        usecols=[
            ID, "season", "pitcher_id", TARGET, "trackman_id",
            "pitch_type_group", *RAW_MECHANICS,
        ],
        low_memory=False,
    )
    trackman = pd.read_csv(
        data_dir / "trackman_history.csv", encoding="utf-8-sig", low_memory=False,
        usecols=[
            "trackman_id", "tagged_pitch_type", "auto_pitch_type",
            "trackman_game_id", "game_date", "pitch_no",
        ],
    ).drop_duplicates("trackman_id", keep=False)
    aligned = aligned.merge(trackman, on="trackman_id", how="left", validate="one_to_one")
    if raw is None:
        raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    context_columns = [
        ID, "game_month", "inning", "balls_before", "strikes_before",
        "outs_before", "pitcher_hand", "batter_hand", "num_runners_on",
        "base_state", "li",
    ]
    context = raw[context_columns].copy()
    context["_v33_order"] = np.arange(len(context), dtype=np.int64)
    context["_v32_order"] = context["_v33_order"]
    auxiliary = derive_auxiliary_labels(raw)
    context = context.merge(auxiliary, on=ID, how="left", validate="one_to_one")
    aligned = aligned.merge(context, on=ID, how="left", validate="one_to_one")
    if aligned._v33_order.isna().any():
        raise RuntimeError("Aligned V33 rows are missing official context")
    aligned["pitcher_id"] = aligned.pitcher_id.map(normalise_id)
    aligned["batter_hand"] = aligned.batter_hand.map(normalise_id)
    aligned["pitch_family"] = _pitch_family(
        aligned.tagged_pitch_type, aligned.auto_pitch_type
    )
    sign = _hand_sign(aligned.pitcher_hand)
    aligned["arm_horz_break"] = (
        pd.to_numeric(aligned.horz_break, errors="coerce").to_numpy(float) * sign
    ).astype(np.float32)
    aligned["arm_rel_side"] = (
        pd.to_numeric(aligned.rel_side, errors="coerce").to_numpy(float) * sign
    ).astype(np.float32)
    aligned["game_date"] = pd.to_datetime(aligned.game_date, errors="coerce")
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
    return mean, np.sqrt(np.maximum(second - mean**2, 1e-6))


def _mechanic_moments(frame, pitcher, pitch_type, n_pitchers, weights=None):
    shape = (n_pitchers, len(PITCH_TYPES), len(MECHANICS))
    counts = np.zeros(shape, np.float64)
    sums = np.zeros(shape, np.float64)
    squares = np.zeros(shape, np.float64)
    values = frame[list(MECHANICS)].to_numpy(np.float64)
    if weights is None:
        weights = np.ones(len(frame), np.float64)
    for metric in range(len(MECHANICS)):
        valid = np.isfinite(values[:, metric])
        index = (pitcher[valid], pitch_type[valid], np.full(valid.sum(), metric))
        metric_weight = weights[valid]
        np.add.at(counts, index, metric_weight)
        np.add.at(sums, index, metric_weight * values[valid, metric])
        np.add.at(squares, index, metric_weight * values[valid, metric] ** 2)
    return counts, sums, squares


def _role_profile(latest: pd.DataFrame, pitcher_lookup: dict[str, int]) -> np.ndarray:
    columns = (
        "appearances_log", "start_rate", "avg_pitches", "long_rate",
        "entry_inning", "exit_inning", "median_rest", "late_control_delta",
    )
    profile = np.full((len(pitcher_lookup), len(columns)), np.nan, np.float64)
    valid = latest.trackman_game_id.notna()
    appearances = latest.loc[valid].groupby(
        ["pitcher_id", "trackman_game_id"], as_index=False, observed=True
    ).agg(
        pitches=(ID, "size"), entry=("inning", "min"), exit=("inning", "max"),
        date=("game_date", "min"),
    )
    for pitcher_id, rows in appearances.groupby("pitcher_id", observed=True):
        position = pitcher_lookup[pitcher_id]
        dates = rows.date.dropna().sort_values().drop_duplicates()
        rest = dates.diff().dt.days.dropna()
        profile[position, :7] = [
            np.log1p(len(rows)), float(rows.entry.le(1).mean()),
            float(rows.pitches.mean()), float(rows.pitches.ge(40).mean()),
            float(rows.entry.mean()), float(rows.exit.mean()),
            float(rest.median()) if len(rest) else np.nan,
        ]
    early = latest.loc[latest.game_month.le(6)].groupby("pitcher_id", observed=True)[TARGET].mean()
    late = latest.loc[latest.game_month.ge(8)].groupby("pitcher_id", observed=True)[TARGET].mean()
    for pitcher_id in early.index.intersection(late.index):
        profile[pitcher_lookup[pitcher_id], 7] = float(late[pitcher_id] - early[pitcher_id])
    defaults = np.nanmedian(profile, axis=0)
    defaults = np.where(np.isfinite(defaults), defaults, 0.0)
    profile = np.where(np.isfinite(profile), profile, defaults[None, :])
    return profile.astype(np.float32)


def build_v33_state(aligned: pd.DataFrame, target_year: int) -> dict[str, np.ndarray]:
    history = aligned.loc[aligned.season.lt(target_year)].copy()
    if history.empty:
        raise ValueError(f"No V33 Trackman history before {target_year}")
    pitcher_ids = np.asarray(sorted(history.pitcher_id.unique()), dtype=np.str_)
    hand_keys = np.asarray(sorted(history.batter_hand.unique()), dtype=np.str_)
    pitcher_lookup = {value: i for i, value in enumerate(pitcher_ids)}
    hand_lookup = {value: i for i, value in enumerate(hand_keys)}
    type_lookup = {value: i for i, value in enumerate(PITCH_TYPES)}
    p = history.pitcher_id.map(pitcher_lookup).to_numpy(np.int32)
    t = history.pitch_family.map(type_lookup).to_numpy(np.int16)
    h = history.batter_hand.map(hand_lookup).fillna(-1).to_numpy(np.int16)
    balls = pd.to_numeric(history.balls_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    strikes = pd.to_numeric(history.strikes_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    valid_count = (balls >= 0) & (balls <= 3) & (strikes >= 0) & (strikes <= 2)
    count = np.clip(balls * 3 + strikes, 0, 11).astype(np.int16)
    pressure = _pressure(history)
    gap = target_year - 1 - history.season.to_numpy(np.int16)
    weights = np.maximum(0.06, np.power(0.58, np.maximum(gap, 0))).astype(np.float64)
    n_pitchers, n_hands, n_types = len(pitcher_ids), len(hand_keys), len(PITCH_TYPES)

    pitcher_count = np.zeros((n_pitchers, n_types), np.float64)
    count_count = np.zeros((n_pitchers, 12, n_types), np.float64)
    detail_count = np.zeros((n_pitchers, 12, n_hands, n_types), np.float64)
    pressure_count = np.zeros((n_pitchers, 12, 3, n_types), np.float64)
    np.add.at(pitcher_count, (p, t), weights)
    np.add.at(count_count, (p[valid_count], count[valid_count], t[valid_count]), weights[valid_count])
    valid_detail = valid_count & (h >= 0)
    np.add.at(detail_count, (p[valid_detail], count[valid_detail], h[valid_detail], t[valid_detail]), weights[valid_detail])
    np.add.at(pressure_count, (p[valid_count], count[valid_count], pressure[valid_count], t[valid_count]), weights[valid_count])

    global_type_count = pitcher_count.sum(axis=0)
    global_mix = (global_type_count + 2.0) / (global_type_count.sum() + 2.0*n_types)
    pitcher_n = pitcher_count.sum(axis=1)
    global_count_count = count_count.sum(axis=0)

    event_type_rate = np.zeros((len(OUTCOMES), n_pitchers, n_types), np.float64)
    event_count_rate = np.zeros((len(OUTCOMES), n_pitchers, 12, n_types), np.float64)
    event_detail_rate = np.zeros((len(OUTCOMES), n_pitchers, 12, n_hands, n_types), np.float64)
    event_pressure_rate = np.zeros((len(OUTCOMES), n_pitchers, 12, 3, n_types), np.float64)
    pitcher_event_overall = np.zeros((len(OUTCOMES), n_pitchers), np.float64)
    global_event_rate = np.zeros((len(OUTCOMES), n_types), np.float64)
    global_count_event_rate = np.zeros((len(OUTCOMES), 12, n_types), np.float64)
    for event_index, outcome in enumerate(OUTCOMES):
        if outcome == "success":
            value = history[TARGET].fillna(0).to_numpy(np.float64)
            valid_event = np.isfinite(history[TARGET].to_numpy(float))
        else:
            value = history[f"aux_{outcome}"].fillna(0).to_numpy(np.float64)
            valid_event = history[f"aux_{outcome}_mask"].fillna(0).to_numpy(float) > .5
        event_weight = weights * valid_event
        type_valid_count = np.zeros((n_pitchers, n_types), np.float64)
        type_sum = np.zeros_like(type_valid_count)
        np.add.at(type_valid_count, (p, t), event_weight)
        np.add.at(type_sum, (p, t), event_weight * value)
        global_valid_count = type_valid_count.sum(axis=0)
        global_sum = type_sum.sum(axis=0)
        global_overall = float(global_sum.sum() / np.maximum(global_valid_count.sum(), 1.0))
        global_rate = (global_sum + 350.0*global_overall) / (global_valid_count + 350.0)
        global_event_rate[event_index] = global_rate
        pitcher_event_overall[event_index] = (
            type_sum.sum(axis=1) + 400.0*global_overall
        ) / (type_valid_count.sum(axis=1) + 400.0)
        type_rate = (type_sum + 240.0*global_rate[None, :]) / (type_valid_count + 240.0)
        event_type_rate[event_index] = type_rate

        cvalid = np.zeros_like(count_count)
        csum = np.zeros_like(count_count)
        cv = valid_count
        np.add.at(cvalid, (p[cv], count[cv], t[cv]), event_weight[cv])
        np.add.at(csum, (p[cv], count[cv], t[cv]), event_weight[cv] * value[cv])
        global_cvalid = cvalid.sum(axis=0)
        global_csum = csum.sum(axis=0)
        global_crate = (global_csum + 500.0*global_rate[None, :]) / (global_cvalid + 500.0)
        global_count_event_rate[event_index] = global_crate
        count_prior = 0.70*type_rate[:, None, :] + 0.30*global_crate[None, :, :]
        count_rate = (csum + 110.0*count_prior) / (cvalid + 110.0)
        event_count_rate[event_index] = count_rate

        dvalid = np.zeros_like(detail_count)
        dsum = np.zeros_like(detail_count)
        dv = valid_detail
        np.add.at(dvalid, (p[dv], count[dv], h[dv], t[dv]), event_weight[dv])
        np.add.at(dsum, (p[dv], count[dv], h[dv], t[dv]), event_weight[dv] * value[dv])
        event_detail_rate[event_index] = (
            dsum + 50.0*count_rate[:, :, None, :]
        ) / (dvalid + 50.0)

        qvalid = np.zeros_like(pressure_count)
        qsum = np.zeros_like(pressure_count)
        np.add.at(qvalid, (p[cv], count[cv], pressure[cv], t[cv]), event_weight[cv])
        np.add.at(qsum, (p[cv], count[cv], pressure[cv], t[cv]), event_weight[cv] * value[cv])
        event_pressure_rate[event_index] = (
            qsum + 70.0*count_rate[:, :, None, :]
        ) / (qvalid + 70.0)

    mechanic_count, mechanic_sum, mechanic_sq = _mechanic_moments(
        history, p, t, n_pitchers, weights
    )
    global_mc = mechanic_count.sum(axis=0)
    global_ms = mechanic_sum.sum(axis=0)
    global_mss = mechanic_sq.sum(axis=0)
    global_mean = global_ms / np.maximum(global_mc, 1.0)
    global_std = np.sqrt(np.maximum(
        global_mss/np.maximum(global_mc, 1.0) - global_mean**2, 1e-6
    ))
    mechanic_mean, mechanic_std = _moments(
        mechanic_sum, mechanic_sq, mechanic_count,
        global_mean[None, ...], global_std[None, ...], 100.0,
    )

    latest_season = history.groupby("pitcher_id", observed=True).season.max()
    latest = history.merge(
        latest_season.rename("_latest_season"), left_on="pitcher_id",
        right_index=True, how="left", validate="many_to_one",
    )
    latest = latest.loc[latest.season.eq(latest._latest_season)].sort_values(
        ["pitcher_id", "_v33_order"], kind="stable"
    )
    recent = latest.groupby("pitcher_id", sort=False, observed=True).tail(200)
    rp = recent.pitcher_id.map(pitcher_lookup).to_numpy(np.int32)
    rt = recent.pitch_family.map(type_lookup).to_numpy(np.int16)
    recent_count = np.zeros((n_pitchers, n_types), np.float64)
    np.add.at(recent_count, (rp, rt), 1.0)
    recent_event_rate = np.zeros((len(OUTCOMES), n_pitchers, n_types), np.float64)
    for event_index, outcome in enumerate(OUTCOMES):
        if outcome == "success":
            value = recent[TARGET].fillna(0).to_numpy(np.float64)
            valid_event = np.ones(len(recent), bool)
        else:
            value = recent[f"aux_{outcome}"].fillna(0).to_numpy(np.float64)
            valid_event = recent[f"aux_{outcome}_mask"].fillna(0).to_numpy(float) > .5
        valid_counts = np.zeros_like(recent_count)
        event_sum = np.zeros_like(recent_count)
        np.add.at(valid_counts, (rp[valid_event], rt[valid_event]), 1.0)
        np.add.at(event_sum, (rp[valid_event], rt[valid_event]), value[valid_event])
        recent_event_rate[event_index] = (
            event_sum + 90.0*event_type_rate[event_index]
        ) / (valid_counts + 90.0)
    rmc, rms, rmss = _mechanic_moments(recent, rp, rt, n_pitchers)
    recent_mean, recent_std = _moments(
        rms, rmss, rmc, mechanic_mean, mechanic_std, 50.0
    )
    latest_season_array = np.full(n_pitchers, target_year-1, np.int16)
    for pitcher_id, season in latest_season.items():
        latest_season_array[pitcher_lookup[pitcher_id]] = int(season)

    state = {
        "version": np.asarray([33], np.int16),
        "target_year": np.asarray([target_year], np.int16),
        "pitcher_ids": pitcher_ids,
        "hand_keys": hand_keys,
        "global_mix": global_mix,
        "pitcher_count": pitcher_count,
        "count_count": count_count,
        "detail_count": detail_count,
        "pressure_count": pressure_count,
        "pitcher_event_overall": pitcher_event_overall,
        "event_type_rate": event_type_rate,
        "event_count_rate": event_count_rate,
        "event_detail_rate": event_detail_rate,
        "event_pressure_rate": event_pressure_rate,
        "global_event_rate": global_event_rate,
        "global_count_event_rate": global_count_event_rate,
        "mechanic_mean": mechanic_mean,
        "mechanic_std": mechanic_std,
        "recent_count": recent_count,
        "recent_event_rate": recent_event_rate,
        "recent_mean": recent_mean,
        "recent_std": recent_std,
        "role_profile": _role_profile(latest, pitcher_lookup),
        "last_season": latest_season_array,
    }
    return {
        key: value.astype(np.float32)
        if isinstance(value, np.ndarray) and value.dtype == np.float64 else value
        for key, value in state.items()
    }


def save_v33_state(path: Path, state: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **state)


def load_v33_state(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        state = {key: loaded[key] for key in loaded.files}
    if int(state["version"][0]) != 33:
        raise ValueError("Invalid V33 state")
    return state


def _official_broad_mix(rows: pd.DataFrame) -> np.ndarray:
    first = np.column_stack([
        pd.to_numeric(rows.asof_pitcher_fastball_rate, errors="coerce"),
        pd.to_numeric(rows.asof_pitcher_breaking_rate, errors="coerce"),
        pd.to_numeric(rows.asof_pitcher_offspeed_rate, errors="coerce"),
    ]).astype(np.float64)
    other = np.clip(1.0 - np.nansum(first, axis=1), 0.0, 1.0)
    output = np.nan_to_num(np.column_stack([first, other]), nan=0.0)
    bad = output.sum(axis=1) <= 1e-8
    output[bad] = np.asarray([.5, .3, .19, .01])
    return output/output.sum(axis=1, keepdims=True)


def _component_anchor(rows: pd.DataFrame, outcome: str, global_rate: float) -> np.ndarray:
    n = pd.to_numeric(rows.asof_pitcher_n, errors="coerce").fillna(0).clip(lower=0).to_numpy(float)
    column = "asof_pitcher_success_rate" if outcome == "success" else f"asof_pitcher_{outcome}_rate"
    rate = pd.to_numeric(rows[column], errors="coerce").fillna(global_rate).clip(.01, .99).to_numpy(float)
    career = (n*rate + 450.0*global_rate)/(n+450.0)
    if outcome == "success" and "v28_success_smooth_80" in rows:
        season = pd.to_numeric(rows.v28_success_smooth_80, errors="coerce").fillna(
            pd.Series(career, index=rows.index)
        ).to_numpy(float)
    else:
        v14_column = f"v14_season_pitcher_pitcher_{outcome}_true_smooth_80"
        if v14_column not in rows:
            return career
        season = pd.to_numeric(rows[v14_column], errors="coerce").fillna(
            pd.Series(career, index=rows.index)
        ).to_numpy(float)
    season_n = pd.to_numeric(
        rows.get("v14_season_pitcher_n", 0), errors="coerce"
    )
    if not isinstance(season_n, pd.Series):
        season_n = pd.Series(season_n, index=rows.index)
    season_n = season_n.fillna(0).clip(lower=0).to_numpy(float)
    weight = .55*season_n/(season_n+150.0)
    return np.clip((1-weight)*career + weight*season, .01, .99)


def transform_v33(rows: pd.DataFrame, state: dict[str, np.ndarray]) -> pd.DataFrame:
    pitcher_lookup = {
        value: i for i, value in enumerate(state["pitcher_ids"].astype(str).tolist())
    }
    hand_lookup = {
        value: i for i, value in enumerate(state["hand_keys"].astype(str).tolist())
    }
    ppos = rows.pitcher_id.map(normalise_id).map(pitcher_lookup).fillna(-1).to_numpy(np.int32)
    hpos = rows.batter_hand.map(normalise_id).map(hand_lookup).fillna(-1).to_numpy(np.int16)
    matched = ppos >= 0
    valid_hand = hpos >= 0
    safe_p = np.maximum(ppos, 0)
    safe_h = np.maximum(hpos, 0)
    balls = pd.to_numeric(rows.balls_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    strikes = pd.to_numeric(rows.strikes_before, errors="coerce").fillna(-1).to_numpy(np.int16)
    valid_count = (balls >= 0) & (balls <= 3) & (strikes >= 0) & (strikes <= 2)
    count_pos = np.clip(balls*3+strikes, 0, 11).astype(np.int16)
    pressure_pos = _pressure(rows)

    broad = _official_broad_mix(rows)
    global_mix = state["global_mix"].astype(np.float64)
    pcount = state["pitcher_count"][safe_p].astype(np.float64)
    pn = pcount.sum(axis=1)
    pmix = (pcount + 300.0*global_mix)/(pn[:, None]+300.0)
    official = np.zeros_like(pmix)
    for broad_index in range(len(BROAD_TYPES)):
        type_mask = TYPE_TO_BROAD == broad_index
        within = pmix[:, type_mask]
        within /= np.maximum(within.sum(axis=1, keepdims=True), 1e-8)
        official[:, type_mask] = broad[:, [broad_index]]*within
    ccount = state["count_count"][safe_p, count_pos].astype(np.float64)
    ccount[~valid_count] = 0
    cn = ccount.sum(axis=1)
    cmix = (ccount + 150.0*pmix)/(cn[:, None]+150.0)
    dcount = state["detail_count"][safe_p, count_pos, safe_h].astype(np.float64)
    dcount[~(valid_count & valid_hand)] = 0
    dn = dcount.sum(axis=1)
    dmix = (dcount + 45.0*cmix)/(dn[:, None]+45.0)
    qcount = state["pressure_count"][safe_p, count_pos, pressure_pos].astype(np.float64)
    qcount[~valid_count] = 0
    qn = qcount.sum(axis=1)
    qmix = (qcount + 65.0*cmix)/(qn[:, None]+65.0)
    drel, qrel = dn/(dn+45.0), qn/(qn+65.0)
    historical = (cmix+drel[:, None]*dmix+qrel[:, None]*qmix)/(1+drel[:, None]+qrel[:, None])
    ratio = np.clip(historical/np.clip(pmix, 1e-4, None), .45, 2.20)
    mix = official*ratio
    mix /= mix.sum(axis=1, keepdims=True)
    mix[~matched] = official[~matched]

    count_rate = state["event_count_rate"][:, safe_p, count_pos].astype(np.float64)
    detail_rate = state["event_detail_rate"][:, safe_p, count_pos, safe_h].astype(np.float64)
    pressure_rate = state["event_pressure_rate"][:, safe_p, count_pos, pressure_pos].astype(np.float64)
    context_rate = (
        count_rate + drel[None, :, None]*detail_rate
        + qrel[None, :, None]*pressure_rate
    )/(1+drel[None, :, None]+qrel[None, :, None])
    for event_index in range(len(OUTCOMES)):
        context_rate[event_index, ~matched] = state["global_count_event_rate"][event_index, count_pos[~matched]]
    historical_overall = state["pitcher_event_overall"][:, safe_p].astype(np.float64)
    historical_overall[:, ~matched] = np.mean(state["global_event_rate"], axis=1)[:, None]

    output: dict[str, np.ndarray] = {
        "v33_tm_available": matched.astype(np.float32),
        "v33_exact_pitcher_n_log": np.log1p(pn)*matched,
        "v33_exact_context_n_log": np.log1p(dn+qn)*matched,
        "v33_exact_mix_entropy": -np.sum(mix*np.log(np.clip(mix, 1e-8, 1)), axis=1),
        "v33_exact_mix_max": mix.max(axis=1),
    }
    row_event_control = []
    recent_event_expected = []
    recent_n = state["recent_count"][safe_p].sum(axis=1).astype(np.float64)
    for event_index, outcome in enumerate(OUTCOMES):
        global_anchor = float(np.mean(state["global_event_rate"][event_index]))
        anchor = _component_anchor(rows, outcome, global_anchor)
        delta = np.clip(
            _logit(context_rate[event_index])
            - _logit(historical_overall[event_index, :, None]),
            -.80, .80,
        )
        type_event = _sigmoid(_logit(anchor)[:, None] + delta)
        expected = np.sum(mix*type_event, axis=1)
        official_expected = np.sum(official*type_event, axis=1)
        recent_delta = np.clip(
            _logit(state["recent_event_rate"][event_index, safe_p])
            - _logit(historical_overall[event_index, :, None]),
            -.80, .80,
        )
        recent_type = _sigmoid(_logit(anchor)[:, None] + recent_delta)
        recent_expected = np.sum(mix*recent_type, axis=1)
        recent_expected[~matched] = expected[~matched]
        row_event_control.append(type_event)
        recent_event_expected.append(recent_expected)
        output[f"v33_expected_{outcome}"] = expected
        output[f"v33_official_expected_{outcome}"] = official_expected
        output[f"v33_context_gain_{outcome}"] = expected-official_expected
        output[f"v33_recent_delta_{outcome}"] = recent_expected-expected
        for type_index, pitch_type in enumerate(PITCH_TYPES):
            output[f"v33_{outcome}_{pitch_type}"] = type_event[:, type_index]
    row_event_control = np.asarray(row_event_control)
    output["v33_failure_load"] = (
        output["v33_expected_reverse"] + output["v33_expected_middle"]
        + output["v33_expected_ball"]
    )
    union_proxy = 1.0 - (
        (1-output["v33_expected_reverse"])
        * (1-output["v33_expected_middle"])
        * (1-output["v33_expected_ball"])
    )
    output["v33_success_vs_failure_union"] = output["v33_expected_success"]-(1-union_proxy)
    output["v33_recent_mean_reversion_success"] = -output["v33_recent_delta_success"]*recent_n/(recent_n+120.0)
    for type_index, pitch_type in enumerate(PITCH_TYPES):
        output[f"v33_mix_{pitch_type}"] = mix[:, type_index]
        output[f"v33_mix_delta_{pitch_type}"] = mix[:, type_index]-official[:, type_index]

    mechanic_mean = state["mechanic_mean"][safe_p].astype(np.float64)
    mechanic_std = state["mechanic_std"][safe_p].astype(np.float64)
    recent_mean = state["recent_mean"][safe_p].astype(np.float64)
    recent_std = state["recent_std"][safe_p].astype(np.float64)
    expected_mean = np.sum(mix[..., None]*mechanic_mean, axis=1)
    expected_std = np.sqrt(np.sum(mix[..., None]*mechanic_std**2, axis=1))
    recent_expected_mean = np.sum(mix[..., None]*recent_mean, axis=1)
    recent_expected_std = np.sqrt(np.sum(mix[..., None]*recent_std**2, axis=1))
    for metric_index, metric in enumerate(MECHANICS):
        shift = np.clip(
            (recent_expected_mean[:, metric_index]-expected_mean[:, metric_index])
            / np.maximum(expected_std[:, metric_index], 1e-3), -5, 5,
        )
        ratio_std = np.clip(
            recent_expected_std[:, metric_index]/np.maximum(expected_std[:, metric_index], 1e-3),
            .25, 4,
        )
        output[f"v33_expected_{metric}_mean"] = np.where(matched, expected_mean[:, metric_index], np.nan)
        output[f"v33_expected_{metric}_std"] = np.where(matched, expected_std[:, metric_index], np.nan)
        output[f"v33_recent_{metric}_shift_z"] = np.where(matched, shift, np.nan)
        output[f"v33_recent_{metric}_std_ratio"] = np.where(matched, ratio_std, np.nan)
        type_means = mechanic_mean[:, :, metric_index]
        centre = np.sum(mix*type_means, axis=1)
        separation = np.sqrt(np.sum(mix*(type_means-centre[:, None])**2, axis=1))
        output[f"v33_arsenal_{metric}_separation"] = np.where(matched, separation, np.nan)

    role = state["role_profile"][safe_p].astype(np.float64)
    role[~matched] = np.nanmedian(state["role_profile"], axis=0)
    role_names = (
        "appearances_log", "start_rate", "avg_pitches", "long_rate",
        "entry_inning", "exit_inning", "median_rest", "late_control_delta",
    )
    for index, name in enumerate(role_names):
        output[f"v33_role_{name}"] = role[:, index]
    inning = pd.to_numeric(rows.inning, errors="coerce").fillna(1).to_numpy(float)
    li = pd.to_numeric(rows.li, errors="coerce").fillna(1).to_numpy(float)
    output["v33_role_inning_stress"] = np.maximum(inning-role[:, 5], 0)
    output["v33_reliever_pressure"] = (1-role[:, 1])*np.maximum(li-1, 0)
    output["v33_source_gap"] = (
        int(state["target_year"][0])-state["last_season"][safe_p]
    )*matched

    result = pd.DataFrame(output, index=rows.index)
    result["v33_expected_pitch"] = np.asarray(PITCH_TYPES, object)[mix.argmax(axis=1)]
    failure_matrix = np.column_stack([
        result.v33_expected_reverse, result.v33_expected_middle, result.v33_expected_ball,
    ])
    result["v33_expected_failure"] = np.asarray(["reverse", "middle", "ball"], object)[failure_matrix.argmax(axis=1)]
    result["v33_role_bucket"] = np.select(
        [role[:, 1] >= .65, role[:, 3] >= .35],
        ["starter", "long_relief"], default="reliever",
    )
    for column in result:
        if column not in V33_CAT_COLUMNS:
            result[column] = pd.to_numeric(result[column], errors="coerce").astype(np.float32)
    return result


def ensure_v33_schema(frame: pd.DataFrame, columns: list[str], categories: list[str]) -> pd.DataFrame:
    output = frame.reindex(columns=columns).copy()
    for column in categories:
        if column in output:
            output[column] = output[column].fillna("?").astype(str)
    return output
