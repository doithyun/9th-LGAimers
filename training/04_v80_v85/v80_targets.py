"""Leakage-safe V80 cause targets, priors, and conditional anchors.

The reconstructed labels are ordered from the most directly observed failure
mode to the residual one:

    middle-any -> reverse-only -> outside-residual -> success

Every calibrator is trained only on its corresponding conditional risk set.
The outside label is intentionally named *residual*: without the pitch location
it is not an independently observed geometrical large miss.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from v33_features import ID


TARGET = "control_success"
STAGES = ("middle", "reverse", "outside")
STATE_NAMES = ("success", "middle", "reverse", "outside")
ANCHOR_FEATURES = (
    "v80_anchor_success",
    "v80_anchor_middle",
    "v80_anchor_reverse",
    "v80_anchor_outside",
    "v80_current_reliability",
    "v80_overlap_prior",
)


def normalise_id(value: object) -> str:
    if pd.isna(value):
        return "__MISSING__"
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        return text[:-2]
    return text


def _safe_auxiliary_labels(raw: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct pitch outcomes after an explicit stable chronology sort."""
    required = {
        ID, "pitcher_id", "season", "asof_pitcher_n",
        "asof_pitcher_reverse_rate", "asof_pitcher_middle_rate",
        "asof_pitcher_ball_rate", "asof_pitcher_strike_rate",
    }
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"V80 auxiliary reconstruction missing columns: {missing}")

    columns = [
        ID, "pitcher_id", "season", "asof_pitcher_n",
        "asof_pitcher_reverse_rate", "asof_pitcher_middle_rate",
        "asof_pitcher_ball_rate", "asof_pitcher_strike_rate",
    ]
    ordered = raw[columns].copy()
    ordered[ID] = ordered[ID].astype(str)
    ordered["_v80_order"] = np.arange(len(ordered), dtype=np.int64)
    pitcher_missing = (
        ordered.pitcher_id.isna()
        | ordered.pitcher_id.astype(str).str.strip().isin(["", "nan", "None"])
    )
    ordered["_v80_pitcher"] = ordered.pitcher_id.map(normalise_id)
    # Never connect unrelated rows merely because their pitcher ID is missing.
    ordered.loc[pitcher_missing, "_v80_pitcher"] = (
        "__MISSING_ROW_" + ordered.loc[pitcher_missing, "_v80_order"].astype(str)
    )
    ordered = ordered.sort_values(
        ["_v80_pitcher", "season", "asof_pitcher_n", "_v80_order"],
        kind="stable",
    )
    group = ordered.groupby("_v80_pitcher", sort=False, observed=True)
    next_n = group["asof_pitcher_n"].shift(-1)
    next_season = group["season"].shift(-1)
    step = (
        next_season.eq(ordered.season)
        & (next_n - ordered.asof_pitcher_n).between(0.99, 1.01)
        & ~pitcher_missing.reindex(ordered.index).fillna(True)
    )
    output = pd.DataFrame({ID: ordered[ID], "_v80_order": ordered._v80_order})
    rate_columns = {
        "reverse": "asof_pitcher_reverse_rate",
        "middle": "asof_pitcher_middle_rate",
        "ball": "asof_pitcher_ball_rate",
        "strike": "asof_pitcher_strike_rate",
    }
    for name, column in rate_columns.items():
        next_rate = group[column].shift(-1)
        current_rate = pd.to_numeric(ordered[column], errors="coerce")
        next_rate = pd.to_numeric(next_rate, errors="coerce")
        current_n = pd.to_numeric(ordered.asof_pitcher_n, errors="coerce")
        following_n = pd.to_numeric(next_n, errors="coerce")
        delta = following_n * next_rate - current_n * current_rate
        valid = step & delta.notna() & current_rate.notna() & next_rate.notna()
        output[f"aux_{name}"] = (delta > 0.5).astype(np.float32)
        output[f"aux_{name}_mask"] = valid.astype(np.float32)
    output = output.sort_values("_v80_order", kind="stable").drop(
        columns="_v80_order"
    )
    if not output[ID].is_unique:
        raise RuntimeError("V80 reconstructed row_id is not unique")
    return output.reset_index(drop=True)


def build_auxiliary_table(raw: pd.DataFrame) -> pd.DataFrame:
    return _safe_auxiliary_labels(raw).set_index(ID, drop=False)


def build_cause_targets(
    rows: pd.DataFrame, auxiliary: pd.DataFrame,
) -> dict[str, np.ndarray]:
    aligned = auxiliary.reindex(rows[ID].astype(str))
    if aligned[ID].isna().any():
        raise RuntimeError("Missing V80 reconstructed auxiliary rows")
    target = pd.to_numeric(rows[TARGET], errors="coerce")
    if target.isna().any():
        raise RuntimeError("V80 training targets contain missing control_success")
    success = target.to_numpy(np.int8) > 0
    reverse_flag = aligned.aux_reverse.to_numpy(np.float32) > 0.5
    middle_flag = aligned.aux_middle.to_numpy(np.float32) > 0.5
    valid = (
        (aligned.aux_reverse_mask.to_numpy(np.float32) > 0.5)
        & (aligned.aux_middle_mask.to_numpy(np.float32) > 0.5)
    )
    failure = ~success

    # Observable causes first; the remaining failed rows form the residual.
    middle = failure & middle_flag
    risk_middle = valid
    risk_reverse = valid & ~middle
    reverse = risk_reverse & failure & reverse_flag
    risk_outside = risk_reverse & ~reverse
    outside = risk_outside & failure

    partition = (
        success.astype(np.int8) + middle.astype(np.int8)
        + reverse.astype(np.int8) + outside.astype(np.int8)
    )
    if not np.all(partition[valid] == 1):
        raise RuntimeError("V80 valid rows do not form an exclusive partition")
    if np.any(reverse & ~risk_reverse) or np.any(outside & ~risk_outside):
        raise RuntimeError("V80 cause target appears outside its risk set")
    return {
        "valid": valid,
        "success": success.astype(np.int8),
        "middle": middle.astype(np.int8),
        "reverse": reverse.astype(np.int8),
        "outside": outside.astype(np.int8),
        "risk_middle": risk_middle,
        "risk_reverse": risk_reverse,
        "risk_outside": risk_outside,
    }


def build_cause_prior_state(
    raw: pd.DataFrame,
    auxiliary: pd.DataFrame,
    target_year: int,
    shrink_strength: float = 120.0,
    overlap_strength: float = 60.0,
) -> dict[str, np.ndarray]:
    """Fit pitcher cause priors from completed seasons before target_year."""
    history = raw.loc[pd.to_numeric(raw.season, errors="coerce").lt(target_year)].copy()
    if history.empty:
        raise ValueError(f"No V80 cause history before {target_year}")
    causes = build_cause_targets(history, auxiliary)
    valid = causes["valid"]
    if valid.sum() < 1000:
        raise RuntimeError(f"Too few valid V80 cause rows before {target_year}")
    seasons = pd.to_numeric(history.season, errors="coerce").to_numpy(np.int16)
    gaps = target_year - 1 - seasons
    weights = np.maximum(0.12, np.power(0.62, np.maximum(gaps, 0))).astype(np.float64)
    weights *= valid.astype(np.float64)
    states = np.column_stack([
        causes["success"], causes["middle"], causes["reverse"], causes["outside"],
    ]).astype(np.float64)
    global_sum = np.sum(states * weights[:, None], axis=0)
    global_state = global_sum / max(weights.sum(), 1.0)
    global_state = np.maximum(global_state, 1e-5)
    global_state /= global_state.sum()

    pitcher = history.pitcher_id.map(normalise_id)
    valid_pitcher = ~pitcher.eq("__MISSING__")
    pitcher_ids = np.asarray(sorted(pitcher.loc[valid_pitcher].unique()), dtype=np.str_)
    lookup = {value: index for index, value in enumerate(pitcher_ids)}
    mapped = pitcher.map(lookup)
    aggregate = mapped.notna().to_numpy()
    pindex = mapped.loc[aggregate].to_numpy(np.int32)
    counts = np.zeros(len(pitcher_ids), np.float64)
    sums = np.zeros((len(pitcher_ids), len(STATE_NAMES)), np.float64)
    np.add.at(counts, pindex, weights[aggregate])
    for state_index in range(len(STATE_NAMES)):
        np.add.at(
            sums[:, state_index], pindex,
            weights[aggregate] * states[aggregate, state_index],
        )
    pitcher_state = (
        sums + shrink_strength * global_state[None, :]
    ) / (counts[:, None] + shrink_strength)
    pitcher_state = np.maximum(pitcher_state, 1e-5)
    pitcher_state /= pitcher_state.sum(axis=1, keepdims=True)

    aligned = auxiliary.reindex(history[ID].astype(str))
    reverse_flag = aligned.aux_reverse.to_numpy(np.float32) > 0.5
    middle_flag = aligned.aux_middle.to_numpy(np.float32) > 0.5
    reverse_valid = valid & reverse_flag
    overlap = reverse_valid & middle_flag
    reverse_weight = weights * reverse_valid
    overlap_weight = weights * overlap
    global_overlap = float(overlap_weight.sum() / max(reverse_weight.sum(), 1.0))
    overlap_count = np.zeros(len(pitcher_ids), np.float64)
    overlap_sum = np.zeros(len(pitcher_ids), np.float64)
    np.add.at(overlap_count, pindex, reverse_weight[aggregate])
    np.add.at(overlap_sum, pindex, overlap_weight[aggregate])
    pitcher_overlap = (
        overlap_sum + overlap_strength * global_overlap
    ) / (overlap_count + overlap_strength)
    return {
        "version": np.asarray([80], np.int16),
        "target_year": np.asarray([target_year], np.int16),
        "pitcher_ids": pitcher_ids,
        "global_state": global_state.astype(np.float32),
        "pitcher_state": pitcher_state.astype(np.float32),
        "global_overlap": np.asarray([global_overlap], np.float32),
        "pitcher_overlap": np.clip(pitcher_overlap, 0.0, 1.0).astype(np.float32),
        "shrink_strength": np.asarray([shrink_strength], np.float32),
    }


def build_cause_anchors(
    rows: pd.DataFrame, state: dict[str, np.ndarray], current_strength: float = 80.0,
) -> dict[str, np.ndarray]:
    """Transform each row independently into marginal states and hazards."""
    required = {
        "pitcher_id", "v14_season_pitcher_n",
        "v14_season_pitcher_pitcher_success_raw",
        "v14_season_pitcher_pitcher_middle_raw",
        "v14_season_pitcher_pitcher_reverse_raw",
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"V80 cause anchors missing columns: {missing}")
    lookup = {
        str(value): index for index, value in enumerate(state["pitcher_ids"])
    }
    mapped = rows.pitcher_id.map(normalise_id).map(lookup)
    matched = mapped.notna().to_numpy()
    safe = mapped.fillna(0).to_numpy(np.int32)
    prior = np.repeat(
        np.asarray(state["global_state"], np.float64)[None, :], len(rows), axis=0
    )
    prior[matched] = np.asarray(state["pitcher_state"], np.float64)[safe[matched]]
    overlap = np.full(len(rows), float(state["global_overlap"][0]), np.float64)
    overlap[matched] = np.asarray(state["pitcher_overlap"], np.float64)[safe[matched]]

    n = pd.to_numeric(
        rows.v14_season_pitcher_n, errors="coerce"
    ).fillna(0).to_numpy(float)
    success = pd.to_numeric(
        rows.v14_season_pitcher_pitcher_success_raw, errors="coerce"
    ).to_numpy(float)
    middle = pd.to_numeric(
        rows.v14_season_pitcher_pitcher_middle_raw, errors="coerce"
    ).to_numpy(float)
    reverse_any = pd.to_numeric(
        rows.v14_season_pitcher_pitcher_reverse_raw, errors="coerce"
    ).to_numpy(float)
    current_valid = (
        np.isfinite(success) & np.isfinite(middle) & np.isfinite(reverse_any)
        & (n > 0)
    )
    reverse_only = reverse_any * (1.0 - overlap)
    outside = 1.0 - success - middle - reverse_only
    current = np.column_stack([success, middle, reverse_only, outside])
    current = np.where(np.isfinite(current), np.maximum(current, 0.0), 0.0)
    total = current.sum(axis=1)
    usable = current_valid & (total > 1e-8)
    current[usable] /= total[usable, None]
    current[~usable] = prior[~usable]
    reliability = np.where(
        usable, np.maximum(n, 0.0) / (np.maximum(n, 0.0) + current_strength), 0.0
    )
    marginal = reliability[:, None] * current + (1.0 - reliability[:, None]) * prior
    marginal = np.maximum(marginal, 1e-5)
    marginal /= marginal.sum(axis=1, keepdims=True)

    s, m, r, o = marginal.T
    h_middle = np.clip(m, 1e-5, 1.0 - 1e-5)
    h_reverse = np.clip(r / np.maximum(s + r + o, 1e-8), 1e-5, 1.0 - 1e-5)
    h_outside = np.clip(o / np.maximum(s + o, 1e-8), 1e-5, 1.0 - 1e-5)
    hazards = np.column_stack([h_middle, h_reverse, h_outside])
    reconstructed = compose_states(hazards)
    if not np.allclose(reconstructed, marginal, atol=2e-5):
        raise RuntimeError("V80 hazard anchors do not reconstruct marginal states")
    return {
        "hazards": hazards.astype(np.float32),
        "states": marginal.astype(np.float32),
        "reliability": reliability.astype(np.float32),
        "overlap": overlap.astype(np.float32),
        "matched": matched.astype(np.float32),
    }


def anchor_feature_frame(
    anchors: dict[str, np.ndarray], index: pd.Index | None = None,
) -> pd.DataFrame:
    states = np.asarray(anchors["states"], np.float32)
    output = pd.DataFrame({
        "v80_anchor_success": states[:, 0],
        "v80_anchor_middle": states[:, 1],
        "v80_anchor_reverse": states[:, 2],
        "v80_anchor_outside": states[:, 3],
        "v80_current_reliability": np.asarray(anchors["reliability"], np.float32),
        "v80_overlap_prior": np.asarray(anchors["overlap"], np.float32),
    }, index=index)
    if tuple(output.columns) != ANCHOR_FEATURES:
        raise RuntimeError("V80 anchor feature schema changed unexpectedly")
    return output


def compose_success(hazards: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(hazards, np.float64), 1e-5, 1.0 - 1e-5)
    if values.ndim != 2 or values.shape[1] != len(STAGES):
        raise ValueError(f"Expected [rows,{len(STAGES)}] hazards, got {values.shape}")
    return np.prod(1.0 - values, axis=1)


def compose_states(hazards: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(hazards, np.float64), 1e-5, 1.0 - 1e-5)
    if values.ndim != 2 or values.shape[1] != len(STAGES):
        raise ValueError(f"Expected [rows,{len(STAGES)}] hazards, got {values.shape}")
    middle = values[:, 0]
    reverse = (1.0 - middle) * values[:, 1]
    outside = (1.0 - middle) * (1.0 - values[:, 1]) * values[:, 2]
    success = np.prod(1.0 - values, axis=1)
    states = np.column_stack([success, middle, reverse, outside])
    if not np.allclose(states.sum(axis=1), 1.0, atol=1e-7):
        raise RuntimeError("V80 state probabilities do not sum to one")
    return states


def logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(values) - np.log1p(-values)
