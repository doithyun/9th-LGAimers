"""Offline 2025 inference for the fixed V5/V10/V11 ensemble.

Every feature for a test row is computed from that row and statistics saved
from the official 2019-2024 training data.  No statistic is computed across
test rows.
"""

from __future__ import annotations

import math
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ID_COL = "row_id"
TARGET_COL = "control_success"
CAREER_ANCHOR = "smooth_asof_pitcher_success_rate_500"
STATE_ANCHOR = "v10_state_anchor"
V11_ANCHOR = "v11_current_season_anchor"
GATE_COL = "v10_pitcher_gate"

PITCHER_RATE_COLS = [
    "asof_pitcher_success_rate",
    "asof_pitcher_reverse_rate",
    "asof_pitcher_middle_rate",
    "asof_pitcher_ball_rate",
    "asof_pitcher_strike_rate",
]
PITCHMIX_RATE_COLS = [
    "asof_pitcher_fastball_rate",
    "asof_pitcher_breaking_rate",
    "asof_pitcher_offspeed_rate",
]
BATTER_RATE_COLS = ["asof_batter_success_rate", "asof_batter_middle_rate"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["count_state"] = (
        out["balls_before"].astype(str) + "-" + out["strikes_before"].astype(str)
    )
    out["hand_matchup"] = (
        out["pitcher_hand"].astype(str) + "-" + out["batter_hand"].astype(str)
    )
    out["count_diff"] = out["balls_before"] - out["strikes_before"]
    out["is_two_strike"] = out["strikes_before"].eq(2).astype("int8")
    out["is_three_ball"] = out["balls_before"].eq(3).astype("int8")
    out["is_full_count"] = (
        out["balls_before"].eq(3) & out["strikes_before"].eq(2)
    ).astype("int8")
    out["pitcher_ahead"] = out["strikes_before"].gt(out["balls_before"]).astype("int8")
    out["batter_ahead"] = out["balls_before"].gt(out["strikes_before"]).astype("int8")
    out["is_risp"] = (
        out["runner_on_2b"].eq(1) | out["runner_on_3b"].eq(1)
    ).astype("int8")
    out["is_bases_loaded"] = out["num_runners_on"].eq(3).astype("int8")
    out["late_inning"] = out["inning"].ge(7).astype("int8")
    out["close_game"] = out["score_diff_pitcher_team"].abs().le(1).astype("int8")
    for window in (1, 3, 5):
        out[f"success_form_{window}"] = (
            out[f"asof_pitcher_prev{window}_game_success_rate"]
            - out["asof_pitcher_success_rate"]
        )
        out[f"middle_form_{window}"] = (
            out[f"asof_pitcher_prev{window}_game_middle_rate"]
            - out["asof_pitcher_middle_rate"]
        )
    out["success_trend_1v5"] = (
        out["asof_pitcher_prev1_game_success_rate"]
        - out["asof_pitcher_prev5_game_success_rate"]
    )
    return out


def add_v3_row_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["inning_bucket"] = pd.cut(
        out["inning"], [-np.inf, 3, 6, np.inf], labels=["early", "middle", "late"]
    ).astype(str)
    out["pitcher_sample_bucket"] = pd.cut(
        out["asof_pitcher_n"], [-np.inf, 99, 499, 1499, 3999, np.inf],
        labels=["p_lt100", "p_100_499", "p_500_1499", "p_1500_3999", "p_4000_plus"],
    ).astype(str)
    out["batter_sample_bucket"] = pd.cut(
        out["asof_batter_n"], [-np.inf, 99, 499, 1499, 3999, np.inf],
        labels=["b_lt100", "b_100_499", "b_500_1499", "b_1500_3999", "b_4000_plus"],
    ).astype(str)
    out["log_pitcher_n"] = np.log1p(out["asof_pitcher_n"].clip(lower=0))
    out["log_batter_n"] = np.log1p(out["asof_batter_n"].clip(lower=0))
    out["log_pitchmix_n"] = np.log1p(out["asof_pitcher_pitchmix_n"].clip(lower=0))
    return out


def safe_rate(frame: pd.DataFrame, column: str, fallback) -> pd.Series:
    value = pd.to_numeric(frame[column], errors="coerce")
    value = value.fillna(fallback) if isinstance(fallback, pd.Series) else value.fillna(float(fallback))
    return value.clip(0.001, 0.999)


def add_v10_row_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = add_v3_row_features(add_features(frame))
    career = safe_rate(out, "asof_pitcher_success_rate", 0.5)
    recent_success, recent_middle = [], []
    for window in (1, 3, 5):
        recent_success.append(
            safe_rate(out, f"asof_pitcher_prev{window}_game_success_rate", career)
        )
        recent_middle.append(
            safe_rate(
                out,
                f"asof_pitcher_prev{window}_game_middle_rate",
                safe_rate(out, "asof_pitcher_middle_rate", 0.25),
            )
        )
    out["recent_success_blend"] = (
        0.15 * recent_success[0] + 0.30 * recent_success[1] + 0.55 * recent_success[2]
    ).astype(np.float32)
    out["recent_middle_blend"] = (
        0.15 * recent_middle[0] + 0.30 * recent_middle[1] + 0.55 * recent_middle[2]
    ).astype(np.float32)
    out["success_form_acceleration"] = (
        recent_success[0] - 2.0 * recent_success[1] + recent_success[2]
    ).astype(np.float32)
    out["middle_form_acceleration"] = (
        recent_middle[0] - 2.0 * recent_middle[1] + recent_middle[2]
    ).astype(np.float32)
    out["success_form_range"] = (
        pd.concat(recent_success, axis=1).max(axis=1)
        - pd.concat(recent_success, axis=1).min(axis=1)
    ).astype(np.float32)
    out["middle_form_range"] = (
        pd.concat(recent_middle, axis=1).max(axis=1)
        - pd.concat(recent_middle, axis=1).min(axis=1)
    ).astype(np.float32)
    out["recent_vs_career_success"] = (out["recent_success_blend"] - career).astype(np.float32)
    reverse = safe_rate(out, "asof_pitcher_reverse_rate", 0.0)
    middle = safe_rate(out, "asof_pitcher_middle_rate", 0.0)
    ball = safe_rate(out, "asof_pitcher_ball_rate", 0.5)
    strike = safe_rate(out, "asof_pitcher_strike_rate", 0.5)
    out["historical_failure_load"] = (reverse + middle + ball).astype(np.float32)
    out["location_safety_margin"] = (career - middle - reverse).astype(np.float32)
    out["strike_ball_margin"] = (strike - ball).astype(np.float32)
    out["success_strike_gap"] = (career - strike).astype(np.float32)
    for column in [
        "asof_pitcher_success_rate", "asof_pitcher_reverse_rate",
        "asof_pitcher_middle_rate", "asof_pitcher_ball_rate",
        "asof_pitcher_strike_rate", "recent_success_blend", "recent_middle_blend",
    ]:
        probability = safe_rate(out, column, 0.5)
        out[f"logit_{column}"] = np.log(probability / (1.0 - probability)).astype(np.float32)
    out["pressure_bucket"] = pd.cut(
        pd.to_numeric(out["li"], errors="coerce"),
        [-np.inf, 0.7, 1.3, 2.0, np.inf],
        labels=["low", "normal", "high", "extreme"],
    ).astype(str)
    out["count_pressure"] = np.select(
        [out["balls_before"].eq(3), out["strikes_before"].eq(2),
         out["balls_before"].lt(out["strikes_before"])],
        ["must_strike", "putaway", "pitcher_ahead"], default="neutral",
    )
    out["pitcher_form_bucket"] = pd.cut(
        out["recent_vs_career_success"],
        [-np.inf, -0.04, -0.015, 0.015, 0.04, np.inf],
        labels=["down_big", "down", "stable", "up", "up_big"],
    ).astype(str)
    return out


def _lookup(out: pd.DataFrame, table: pd.DataFrame, cols: list[str]):
    if len(cols) == 1:
        sums = out[cols[0]].map(table["sum"]).fillna(0).to_numpy(np.float64)
        counts = out[cols[0]].map(table["count"]).fillna(0).to_numpy(np.float64)
    else:
        keys = pd.MultiIndex.from_frame(out[cols])
        sums = table["sum"].reindex(keys, fill_value=0).to_numpy(np.float64)
        counts = table["count"].reindex(keys, fill_value=0).to_numpy(np.float64)
    return sums, counts


def apply_career_features(frame: pd.DataFrame, state: dict) -> pd.DataFrame:
    out = frame.copy()
    prior = float(state["global_prior"])
    for rate_col, n_col, strength in state["smooth_specs"]:
        n = pd.to_numeric(out[n_col], errors="coerce").fillna(0).clip(lower=0).to_numpy(float)
        rate = pd.to_numeric(out[rate_col], errors="coerce").fillna(prior).to_numpy(float)
        out[f"smooth_{rate_col}_{int(strength)}"] = (
            (n * rate + strength * prior) / (n + strength)
        ).astype(np.float32)
        out[f"reliability_{n_col}_{int(strength)}"] = (n / (n + strength)).astype(np.float32)
    for spec in state["career_specs"]:
        sums, counts = _lookup(out, spec["table"], spec["group_cols"])
        smoothing = float(spec["smoothing"])
        out[f"te_{spec['name']}_rate"] = (
            (sums + smoothing * prior) / (counts + smoothing)
        ).astype(np.float32)
        out[f"te_{spec['name']}_log_count"] = np.log1p(counts).astype(np.float32)
    return out


def apply_horizon_features(frame: pd.DataFrame, state: dict) -> pd.DataFrame:
    out = frame.copy()
    for spec in state["horizon_specs"]:
        sums, counts = _lookup(out, spec["table"], spec["group_cols"])
        smoothing = float(spec["smoothing"])
        prior = float(spec["prior"])
        name, horizon = spec["name"], int(spec["horizon"])
        out[f"te_{name}_last{horizon}_rate"] = (
            (sums + smoothing * prior) / (counts + smoothing)
        ).astype(np.float32)
        out[f"te_{name}_last{horizon}_log_count"] = np.log1p(counts).astype(np.float32)
    return out


def apply_v13_context_features(frame: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Apply player-independent context effects fitted on official train only."""
    out = frame.copy()
    for spec in state.get("v13_context_specs", []):
        sums, counts = _lookup(out, spec["table"], spec["group_cols"])
        smoothing = float(spec["smoothing"])
        prior = float(spec["prior"])
        rate = (sums + smoothing * prior) / (counts + smoothing)
        rate = np.clip(rate, 0.001, 0.999)
        prior_logit = math.log(prior / (1.0 - prior))
        out[f"v13_ctx_{spec['name']}_logit_delta"] = (
            np.log(rate / (1.0 - rate)) - prior_logit
        ).astype(np.float32)
        out[f"v13_ctx_{spec['name']}_log_count"] = np.log1p(counts).astype(np.float32)
    return out


def add_rate_block(frame, n_col, rate_cols, prefix, prior_prefix, strengths):
    current_n = pd.to_numeric(frame[n_col], errors="coerce").fillna(0).clip(lower=0)
    prior_n = pd.to_numeric(frame[f"{prior_prefix}_{n_col}"], errors="coerce")
    has_prior = prior_n.notna() & current_n.ge(prior_n)
    season_n = (current_n - prior_n.fillna(current_n)).where(has_prior, 0.0).clip(lower=0)
    frame[f"{prefix}_n"] = season_n.astype(np.float32)
    frame[f"{prefix}_log_n"] = np.log1p(season_n).astype(np.float32)
    for strength in strengths:
        frame[f"{prefix}_reliability_{int(strength)}"] = (
            season_n / (season_n + strength)
        ).astype(np.float32)
    for rate_col in rate_cols:
        short = rate_col.removeprefix("asof_").removesuffix("_rate")
        current_rate = safe_rate(frame, rate_col, 0.5)
        prior_rate = pd.to_numeric(
            frame[f"{prior_prefix}_{rate_col}"], errors="coerce"
        ).clip(0, 1)
        season_sum = (current_n * current_rate - prior_n * prior_rate).where(has_prior, 0.0)
        season_sum = season_sum.clip(lower=0.0).clip(upper=season_n)
        raw_rate = (season_sum / season_n.replace(0, np.nan)).fillna(current_rate)
        frame[f"{prefix}_{short}_raw"] = raw_rate.astype(np.float32)
        frame[f"{prefix}_{short}_delta"] = (raw_rate - current_rate).astype(np.float32)
        for strength in strengths:
            frame[f"{prefix}_{short}_smooth_{int(strength)}"] = (
                (season_sum + strength * current_rate) / (season_n + strength)
            ).astype(np.float32)


def apply_current_season_features(frame: pd.DataFrame, state: dict) -> pd.DataFrame:
    out = frame.copy()
    out = out.merge(state["pitcher_snapshot"], on="pitcher_id", how="left", validate="many_to_one")
    out = out.merge(state["batter_snapshot"], on="batter_id", how="left", validate="many_to_one")
    out["pitcher_previous_season_gap"] = (
        out["season"] - out["prior_pitcher_source_season"]
    ).fillna(99).clip(0, 99).astype(np.float32)
    out["batter_previous_season_gap"] = (
        out["season"] - out["prior_batter_source_season"]
    ).fillna(99).clip(0, 99).astype(np.float32)
    add_rate_block(
        out, "asof_pitcher_n", PITCHER_RATE_COLS,
        "current_season_pitcher", "prior_pitcher", (30.0, 100.0),
    )
    add_rate_block(
        out, "asof_pitcher_pitchmix_n", PITCHMIX_RATE_COLS,
        "current_season_pitchmix", "prior_pitcher", (50.0, 150.0),
    )
    add_rate_block(
        out, "asof_batter_n", BATTER_RATE_COLS,
        "current_season_batter", "prior_batter", (50.0, 150.0),
    )
    prior_cols = [
        c for c in out.columns
        if c.startswith("prior_pitcher_") or c.startswith("prior_batter_")
    ]
    return out.drop(columns=prior_cols)


def _v14_add_rate_block(frame, n_col, rate_cols, prefix, prior_prefix, default_prefix, strengths):
    current_n = pd.to_numeric(frame[n_col], errors="coerce").fillna(0).clip(lower=0)
    prior_n = pd.to_numeric(frame[f"{prior_prefix}_{n_col}"], errors="coerce")
    valid = prior_n.notna() & current_n.ge(prior_n)
    season_n = (current_n - prior_n).where(valid, current_n).clip(lower=0)
    frame[f"{prefix}_n"] = season_n.astype(np.float32)
    frame[f"{prefix}_log_n"] = np.log1p(season_n).astype(np.float32)
    frame[f"{prefix}_is_new"] = (~valid).astype(np.int8)
    frame[f"{prefix}_career_share"] = (season_n / (current_n + 1)).clip(0, 1).astype(np.float32)
    for strength in strengths:
        frame[f"{prefix}_reliability_{strength}"] = (season_n / (season_n + strength)).astype(np.float32)
    for rate_col in rate_cols:
        short = rate_col.removeprefix("asof_").removesuffix("_rate")
        current = safe_rate(frame, rate_col, 0.5).astype(float)
        prior = pd.to_numeric(frame[f"{prior_prefix}_{rate_col}"], errors="coerce").clip(0, 1)
        fallback = pd.to_numeric(frame[f"{default_prefix}_{rate_col}"], errors="coerce").fillna(0.5).clip(0, 1)
        prior_effective = prior.where(valid, fallback).fillna(fallback).clip(0, 1)
        season_sum = (current_n * current - prior_n * prior).where(valid, current_n * current)
        season_sum = season_sum.clip(lower=0).clip(upper=season_n)
        raw = (season_sum / season_n.replace(0, np.nan)).fillna(prior_effective)
        frame[f"{prefix}_{short}_prior"] = prior_effective.astype(np.float32)
        frame[f"{prefix}_{short}_raw"] = raw.astype(np.float32)
        frame[f"{prefix}_{short}_delta_prior"] = (raw - prior_effective).astype(np.float32)
        frame[f"{prefix}_{short}_delta_career"] = (raw - current).astype(np.float32)
        for strength in strengths:
            posterior = (season_sum + strength * prior_effective) / (season_n + strength)
            frame[f"{prefix}_{short}_true_smooth_{strength}"] = posterior.astype(np.float32)
            frame[f"{prefix}_{short}_posterior_sd_{strength}"] = np.sqrt(
                posterior * (1 - posterior) / (season_n + strength + 1)
            ).astype(np.float32)


def apply_v14_current_season_features(frame: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Train-state-only transform; independent of other test rows."""
    if state.get("version") != "v14_feature_state_1":
        raise ValueError("Invalid V14 feature state")
    out = frame.copy().merge(
        state["pitcher_snapshot"], on="pitcher_id", how="left", validate="many_to_one"
    )
    out = out.merge(
        state["batter_snapshot"], on="batter_id", how="left", validate="many_to_one"
    )
    for column, value in state["pitcher_defaults"].items():
        out[f"v14_default_pitcher_{column}"] = np.float32(value)
    for column, value in state["batter_defaults"].items():
        out[f"v14_default_batter_{column}"] = np.float32(value)
    out["v14_pitcher_previous_gap"] = (
        out["season"] - out["v14_prior_pitcher_source_season"]
    ).fillna(99).clip(0, 99).astype(np.float32)
    out["v14_batter_previous_gap"] = (
        out["season"] - out["v14_prior_batter_source_season"]
    ).fillna(99).clip(0, 99).astype(np.float32)
    _v14_add_rate_block(
        out, "asof_pitcher_n", PITCHER_RATE_COLS, "v14_season_pitcher",
        "v14_prior_pitcher", "v14_default_pitcher", (10, 30, 80, 200),
    )
    _v14_add_rate_block(
        out, "asof_pitcher_pitchmix_n", PITCHMIX_RATE_COLS, "v14_season_pitchmix",
        "v14_prior_pitcher", "v14_default_pitcher", (20, 60, 150),
    )
    _v14_add_rate_block(
        out, "asof_batter_n", BATTER_RATE_COLS, "v14_season_batter",
        "v14_prior_batter", "v14_default_batter", (20, 60, 150),
    )
    drop = [c for c in out if c.startswith("v14_prior_") or c.startswith("v14_default_")]
    return out.drop(columns=drop)


def add_v10_anchors(frame: pd.DataFrame) -> None:
    career = safe_rate(frame, CAREER_ANCHOR, 0.5)
    recent = safe_rate(frame, "recent_success_blend", career)
    last1 = safe_rate(frame, "te_pitcher_last1_rate", career)
    last2 = safe_rate(frame, "te_pitcher_last2_rate", career)
    frame[STATE_ANCHOR] = (
        0.55 * career + 0.25 * recent + 0.15 * last1 + 0.05 * last2
    ).clip(0.03, 0.97).astype(np.float32)
    n = pd.to_numeric(frame["asof_pitcher_n"], errors="coerce").fillna(0).clip(lower=0)
    last1_count = np.expm1(
        pd.to_numeric(frame["te_pitcher_last1_log_count"], errors="coerce").fillna(0)
    ).clip(lower=0)
    frame[GATE_COL] = np.sqrt(
        (n / (n + 500.0)) * (0.70 + 0.30 * last1_count / (last1_count + 250.0))
    ).astype(np.float32)


def add_v11_anchor(frame: pd.DataFrame) -> None:
    state = safe_rate(frame, STATE_ANCHOR, safe_rate(frame, CAREER_ANCHOR, 0.5))
    season_rate = safe_rate(
        frame, "current_season_pitcher_pitcher_success_smooth_30", state
    )
    season_n = pd.to_numeric(
        frame["current_season_pitcher_n"], errors="coerce"
    ).fillna(0).clip(lower=0)
    weight = 0.55 * season_n / (season_n + 80.0)
    frame[V11_ANCHOR] = (
        (1.0 - weight) * state + weight * season_rate
    ).clip(0.03, 0.97).astype(np.float32)


def add_v14_anchors(frame: pd.DataFrame) -> None:
    true = safe_rate(
        frame, "v14_season_pitcher_pitcher_success_true_smooth_30",
        safe_rate(frame, STATE_ANCHOR, safe_rate(frame, CAREER_ANCHOR, 0.5)),
    )
    state = safe_rate(frame, STATE_ANCHOR, true)
    n = pd.to_numeric(frame["v14_season_pitcher_n"], errors="coerce").fillna(0).clip(lower=0)
    local = (0.35 + 0.45 * n / (n + 80)).clip(0.35, 0.80)
    frame["v14_true_prior_anchor"] = true.clip(0.03, 0.97).astype(np.float32)
    frame["v14_blended_anchor"] = (
        local * true + (1 - local) * state
    ).clip(0.03, 0.97).astype(np.float32)
    frame[GATE_COL] = np.maximum(
        pd.to_numeric(frame[GATE_COL], errors="coerce").fillna(0), np.sqrt(n / (n + 80))
    ).astype(np.float32)


def encode_categories(frame: pd.DataFrame, state: dict) -> np.ndarray:
    columns = []
    for column in state["cat_cols"]:
        values = frame[column].fillna("__MISSING__").astype(str)
        columns.append(
            values.map(state["cat_maps"][column]).fillna(0).astype("int64").to_numpy()
        )
    return np.column_stack(columns)


def transform(frame: pd.DataFrame, state: dict):
    cats = encode_categories(frame, state)
    nums = frame[state["numeric_cols"]].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    nums = np.where(np.isnan(nums), state["numeric_medians"], nums)
    nums = (nums - state["numeric_means"]) / state["numeric_stds"]
    return cats.astype(np.int64), nums.astype(np.float32)


class InferenceDataset(Dataset):
    def __init__(self, cats, nums, anchor=None, gate=None):
        self.cats = torch.from_numpy(cats)
        self.nums = torch.from_numpy(nums)
        self.anchor = None if anchor is None else torch.from_numpy(anchor.astype(np.float32))
        self.gate = None if gate is None else torch.from_numpy(gate.astype(np.float32))

    def __len__(self):
        return len(self.cats)

    def __getitem__(self, index):
        if self.anchor is None:
            return self.cats[index], self.nums[index]
        return self.cats[index], self.nums[index], self.anchor[index], self.gate[index]


class V13InferenceDataset(Dataset):
    def __init__(self, cats, nums, anchor, career_gate, season_gate):
        self.cats = torch.from_numpy(cats)
        self.nums = torch.from_numpy(nums)
        self.anchor = torch.from_numpy(anchor.astype(np.float32))
        self.career_gate = torch.from_numpy(career_gate.astype(np.float32))
        self.season_gate = torch.from_numpy(season_gate.astype(np.float32))

    def __len__(self):
        return len(self.cats)

    def __getitem__(self, index):
        return (
            self.cats[index], self.nums[index], self.anchor[index],
            self.career_gate[index], self.season_gate[index],
        )


class V15InferenceDataset(Dataset):
    def __init__(self, cats, nums, anchor, gate, auxiliary_anchor):
        self.cats = torch.from_numpy(cats)
        self.nums = torch.from_numpy(nums)
        self.anchor = torch.from_numpy(anchor.astype(np.float32))
        self.gate = torch.from_numpy(gate.astype(np.float32))
        self.auxiliary_anchor = torch.from_numpy(auxiliary_anchor.astype(np.float32))

    def __len__(self):
        return len(self.cats)

    def __getitem__(self, index):
        return (
            self.cats[index], self.nums[index], self.anchor[index],
            self.gate[index], self.auxiliary_anchor[index],
        )


def embedding_dim(column, cardinality):
    if column == "pitcher_id":
        return min(24, max(8, round(math.sqrt(cardinality))))
    if column == "batter_id":
        return min(12, max(4, round(math.sqrt(cardinality) / 2)))
    if column in {"pitcher_team_id", "batter_team_id"}:
        return 4
    return min(6, max(2, round(math.sqrt(cardinality))))


class PitcherEmbeddingMLP(nn.Module):
    def __init__(self, cat_columns, cardinalities, n_numeric):
        super().__init__()
        dims = [embedding_dim(c, n) for c, n in zip(cat_columns, cardinalities)]
        self.embeddings = nn.ModuleList(
            [nn.Embedding(n, d, padding_idx=0) for n, d in zip(cardinalities, dims)]
        )
        self.network = nn.Sequential(
            nn.Linear(sum(dims) + n_numeric, 192), nn.BatchNorm1d(192), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(192, 96), nn.SiLU(), nn.Dropout(0.12),
            nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1),
        )

    def forward(self, cats, nums):
        embedded = [layer(cats[:, i]) for i, layer in enumerate(self.embeddings)]
        return self.network(torch.cat([*embedded, nums], dim=1)).squeeze(1)


class AnchoredDeepFMMoE(nn.Module):
    def __init__(self, cat_cols, cardinalities, n_numeric, embedding_dim=12):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(n, embedding_dim, padding_idx=0) for n in cardinalities]
        )
        self.linear_embeddings = nn.ModuleList(
            [nn.Embedding(n, 1, padding_idx=0) for n in cardinalities]
        )
        self.global_indices = [
            i for i, column in enumerate(cat_cols) if column not in {"pitcher_id", "batter_id"}
        ]
        self.global_expert = nn.Sequential(
            nn.Linear(len(self.global_indices) * embedding_dim + n_numeric, 192),
            nn.BatchNorm1d(192), nn.SiLU(), nn.Dropout(0.16),
            nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        self.id_expert = nn.Sequential(
            nn.Linear(len(cat_cols) * embedding_dim + n_numeric, 192),
            nn.BatchNorm1d(192), nn.SiLU(), nn.Dropout(0.22),
            nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        self.fm_scale = nn.Parameter(torch.tensor(0.02))
        self.linear_scale = nn.Parameter(torch.tensor(0.02))
        self.global_scale = nn.Parameter(torch.tensor(0.10))
        self.id_scale = nn.Parameter(torch.tensor(0.10))

    def forward(self, cats, nums, anchor, reliability):
        fields = [layer(cats[:, i]) for i, layer in enumerate(self.embeddings)]
        stacked = torch.stack(fields, dim=1)
        global_delta = self.global_expert(
            torch.cat([torch.cat([fields[i] for i in self.global_indices], dim=1), nums], dim=1)
        ).squeeze(1)
        id_delta = self.id_expert(torch.cat([stacked.flatten(1), nums], dim=1)).squeeze(1)
        summed = stacked.sum(dim=1)
        fm = (0.5 * (summed.square() - stacked.square().sum(dim=1))).sum(dim=1)
        fm = fm / math.sqrt(stacked.shape[2])
        linear = torch.stack(
            [layer(cats[:, i]).squeeze(1) for i, layer in enumerate(self.linear_embeddings)], dim=1
        ).sum(dim=1)
        return anchor + self.global_scale * global_delta + reliability * (
            self.id_scale * id_delta + self.fm_scale * fm + self.linear_scale * linear
        )


class LowRankCrossLayer(nn.Module):
    def __init__(self, width, rank=32):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x0, x):
        return x + x0 * self.up(torch.tanh(self.down(x))) + self.bias


class ReliabilityGatedDCN(nn.Module):
    def __init__(self, cat_cols, cardinalities, numeric_cols, embedding_dim=10):
        super().__init__()
        n_numeric = len(numeric_cols)
        self.cat_cols = cat_cols
        self.pitcher_index = cat_cols.index("pitcher_id")
        self.batter_index = cat_cols.index("batter_id")
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, embedding_dim, padding_idx=0)
            for cardinality in cardinalities
        ])
        self.global_indices = [
            index for index, column in enumerate(cat_cols)
            if column not in {"pitcher_id", "batter_id"}
        ]
        entity_tokens = (
            "pitcher", "batter", "asof_", "te_", "current_season_",
            "recent_", "success_form", "middle_form",
        )
        global_numeric_indices = [
            index for index, column in enumerate(numeric_cols)
            if not any(token in column for token in entity_tokens)
        ]
        season_tokens = (
            "current_season_", "recent_", "success_form", "middle_form",
            "_last1_", "_last2_", "form_range", "form_acceleration",
        )
        season_numeric_indices = [
            index for index, column in enumerate(numeric_cols)
            if any(token in column for token in season_tokens)
        ]
        self.register_buffer(
            "global_numeric_indices",
            torch.tensor(global_numeric_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "season_numeric_indices",
            torch.tensor(season_numeric_indices, dtype=torch.long),
            persistent=False,
        )
        full_width = len(cat_cols) * embedding_dim + n_numeric
        global_width = len(self.global_indices) * embedding_dim + len(global_numeric_indices)
        season_width = len(season_numeric_indices)
        self.cross_layers = nn.ModuleList([
            LowRankCrossLayer(full_width, 32),
            LowRankCrossLayer(full_width, 32),
        ])
        self.cross_head = nn.Sequential(
            nn.LayerNorm(full_width), nn.Linear(full_width, 128), nn.SiLU(),
            nn.Dropout(0.18), nn.Linear(128, 1),
        )
        self.global_head = nn.Sequential(
            nn.Linear(global_width, 192), nn.BatchNorm1d(192), nn.SiLU(),
            nn.Dropout(0.14), nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        self.season_head = nn.Sequential(
            nn.Linear(season_width, 160), nn.BatchNorm1d(160), nn.SiLU(),
            nn.Dropout(0.12), nn.Linear(160, 48), nn.SiLU(), nn.Linear(48, 1),
        )
        self.global_scale = nn.Parameter(torch.tensor(0.08))
        self.career_scale = nn.Parameter(torch.tensor(0.08))
        self.season_scale = nn.Parameter(torch.tensor(0.08))

    def forward(self, cats, nums, anchor, career_gate, season_gate):
        fields = [embedding(cats[:, i]) for i, embedding in enumerate(self.embeddings)]
        flat = torch.cat([*fields, nums], dim=1)
        crossed = flat
        for layer in self.cross_layers:
            crossed = layer(flat, crossed)
        career_delta = self.cross_head(crossed).squeeze(1)
        global_numbers = nums.index_select(1, self.global_numeric_indices)
        season_numbers = nums.index_select(1, self.season_numeric_indices)
        global_input = torch.cat(
            [*[fields[i] for i in self.global_indices], global_numbers], dim=1
        )
        global_delta = self.global_head(global_input).squeeze(1)
        season_delta = self.season_head(season_numbers).squeeze(1)
        return (
            anchor
            + self.global_scale * global_delta
            + career_gate * self.career_scale * career_delta
            + season_gate * self.season_scale * season_delta
        )


class MultiTaskAnchoredModel(nn.Module):
    def __init__(self, cat_cols, cardinalities, n_numeric, embedding_dim=12):
        super().__init__()
        self.cat_cols = cat_cols
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, embedding_dim, padding_idx=0)
            for cardinality in cardinalities
        ])
        self.linear_embeddings = nn.ModuleList([
            nn.Embedding(cardinality, 1, padding_idx=0)
            for cardinality in cardinalities
        ])
        self.global_indices = [
            index for index, column in enumerate(cat_cols)
            if column not in {"pitcher_id", "batter_id"}
        ]
        global_width = len(self.global_indices) * embedding_dim + n_numeric
        full_width = len(cat_cols) * embedding_dim + n_numeric
        self.global_trunk = nn.Sequential(
            nn.Linear(global_width, 192), nn.BatchNorm1d(192), nn.SiLU(),
            nn.Dropout(0.16), nn.Linear(192, 64), nn.SiLU(),
        )
        self.id_trunk = nn.Sequential(
            nn.Linear(full_width, 192), nn.BatchNorm1d(192), nn.SiLU(),
            nn.Dropout(0.22), nn.Linear(192, 64), nn.SiLU(),
        )
        self.global_main = nn.Linear(64, 1)
        self.id_main = nn.Linear(64, 1)
        self.aux_head = nn.Sequential(
            nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.12), nn.Linear(64, 4)
        )
        self.global_scale = nn.Parameter(torch.tensor(0.10))
        self.id_scale = nn.Parameter(torch.tensor(0.10))
        self.fm_scale = nn.Parameter(torch.tensor(0.02))
        self.linear_scale = nn.Parameter(torch.tensor(0.02))
        self.aux_scale = nn.Parameter(torch.tensor(0.10))

    def forward(self, cats, nums, anchor, gate, auxiliary_anchor):
        fields = [layer(cats[:, index]) for index, layer in enumerate(self.embeddings)]
        stacked = torch.stack(fields, dim=1)
        global_hidden = self.global_trunk(torch.cat(
            [*[fields[index] for index in self.global_indices], nums], dim=1
        ))
        id_hidden = self.id_trunk(torch.cat([stacked.flatten(1), nums], dim=1))
        summed = stacked.sum(1)
        fm = (
            0.5 * (summed.square() - stacked.square().sum(1))
        ).sum(1) / math.sqrt(stacked.shape[2])
        linear = torch.stack([
            layer(cats[:, index]).squeeze(1)
            for index, layer in enumerate(self.linear_embeddings)
        ], dim=1).sum(1)
        main = (
            anchor
            + self.global_scale * self.global_main(global_hidden).squeeze(1)
            + gate * (
                self.id_scale * self.id_main(id_hidden).squeeze(1)
                + self.fm_scale * fm + self.linear_scale * linear
            )
        )
        auxiliary = auxiliary_anchor + self.aux_scale * self.aux_head(
            torch.cat([global_hidden, id_hidden], dim=1)
        )
        return main, auxiliary


@torch.no_grad()
def predict(model, frame, state, device, anchored):
    cats, nums = transform(frame, state)
    if anchored:
        probability = np.clip(
            frame[state["anchor_col"]].to_numpy(np.float32), 0.03, 0.97
        )
        anchor = np.log(probability / (1.0 - probability)).astype(np.float32)
        gate = np.clip(frame[state["gate_col"]].to_numpy(np.float32), 0, 1)
        dataset = InferenceDataset(cats, nums, anchor, gate)
    else:
        dataset = InferenceDataset(cats, nums)
    loader = DataLoader(dataset, batch_size=32768, shuffle=False, num_workers=0)
    model.eval()
    output = []
    for batch in loader:
        batch = [value.to(device, non_blocking=True) for value in batch]
        logits = model(*batch) if anchored else model(batch[0], batch[1])
        output.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(output)


def load_predict(frame, stem, model_dir, device, anchored=True):
    state = joblib.load(os.path.join(model_dir, f"{stem}_preprocessor.joblib"))
    if anchored:
        model = AnchoredDeepFMMoE(
            state["cat_cols"], state["cardinalities"], len(state["numeric_cols"])
        ).to(device)
    else:
        model = PitcherEmbeddingMLP(
            state["cat_cols"], state["cardinalities"], len(state["numeric_cols"])
        ).to(device)
    model.load_state_dict(
        torch.load(os.path.join(model_dir, f"{stem}.pt"), map_location=device, weights_only=True)
    )
    result = predict(model, frame, state, device, anchored)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


@torch.no_grad()
def load_predict_v13(frame, stem, model_dir, device):
    state = joblib.load(os.path.join(model_dir, f"{stem}_preprocessor.joblib"))
    cats, nums = transform(frame, state)
    probability = np.clip(
        frame[state["anchor_col"]].to_numpy(np.float32), 0.03, 0.97
    )
    anchor = np.log(probability / (1.0 - probability)).astype(np.float32)
    career_gate = np.clip(
        frame[state["gate_col"]].to_numpy(np.float32), 0, 1
    )
    current_n = pd.to_numeric(
        frame["current_season_pitcher_n"], errors="coerce"
    ).fillna(0).clip(lower=0).to_numpy(np.float32)
    current_gate = (current_n / (current_n + 80.0)).astype(np.float32)
    dataset = V13InferenceDataset(cats, nums, anchor, career_gate, current_gate)
    loader = DataLoader(dataset, batch_size=32768, shuffle=False, num_workers=0)
    model = ReliabilityGatedDCN(
        state["cat_cols"], state["cardinalities"], state["numeric_cols"]
    ).to(device)
    model.load_state_dict(
        torch.load(os.path.join(model_dir, f"{stem}.pt"), map_location=device, weights_only=True)
    )
    model.eval()
    output = []
    for batch in loader:
        batch = [value.to(device, non_blocking=True) for value in batch]
        output.append(torch.sigmoid(model(*batch)).cpu().numpy())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(output)


@torch.no_grad()
def load_predict_v15(frame, stem, model_dir, device):
    state = joblib.load(os.path.join(model_dir, f"{stem}_preprocessor.joblib"))
    cats, nums = transform(frame, state)
    probability = np.clip(
        frame[state["anchor_col"]].to_numpy(np.float32), 0.03, 0.97
    )
    anchor = np.log(probability / (1.0 - probability)).astype(np.float32)
    gate = np.clip(frame[state["gate_col"]].to_numpy(np.float32), 0, 1)
    auxiliary_rates = []
    for column in state["aux_rate_cols"]:
        value = pd.to_numeric(frame[column], errors="coerce").fillna(0.5).clip(0.01, 0.99)
        auxiliary_rates.append(value.to_numpy(np.float32))
    auxiliary_probability = np.column_stack(auxiliary_rates)
    auxiliary_anchor = np.log(
        auxiliary_probability / (1.0 - auxiliary_probability)
    ).astype(np.float32)
    dataset = V15InferenceDataset(cats, nums, anchor, gate, auxiliary_anchor)
    loader = DataLoader(dataset, batch_size=32768, shuffle=False, num_workers=0)
    model = MultiTaskAnchoredModel(
        state["cat_cols"], state["cardinalities"], len(state["numeric_cols"])
    ).to(device)
    model.load_state_dict(
        torch.load(os.path.join(model_dir, f"{stem}.pt"), map_location=device, weights_only=True)
    )
    model.eval()
    output = []
    for batch in loader:
        batch = [value.to(device, non_blocking=True) for value in batch]
        logits, _ = model(*batch)
        output.append(torch.sigmoid(logits).cpu().numpy())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(output)


def main():
    started = time.time()
    data_dir, model_dir = "./data", "./model"
    out_path = "./output/submission.csv"
    test = pd.read_csv(os.path.join(data_dir, "test.csv"), encoding="utf-8-sig", low_memory=False)
    sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), encoding="utf-8-sig")
    ids = test[ID_COL].copy()
    history = joblib.load(os.path.join(model_dir, "feature_state.joblib"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # V5 family: each of the three models has 1/3 of the family's 25% weight.
    v5 = apply_career_features(add_v3_row_features(add_features(test)), history)
    p_v5 = (
        load_predict(v5, "v5_baseline", model_dir, device, anchored=False)
        + load_predict(v5, "v5_anchored_42", model_dir, device)
        + load_predict(v5, "v5_anchored_137", model_dir, device)
    ) / 3.0
    del v5
    print(f"V5 family complete: {time.time() - started:.1f}s")

    # V10 family: fixed equal blend, family weight 25%.
    v10 = apply_horizon_features(
        apply_career_features(add_v10_row_features(test), history), history
    )
    add_v10_anchors(v10)
    p_v10 = (
        load_predict(v10, "v10_career", model_dir, device)
        + load_predict(v10, "v10_state", model_dir, device)
    ) / 2.0
    del v10
    print(f"V10 family complete: {time.time() - started:.1f}s")

    # V11: 15% state-features model and 35% current-season-anchor model.
    current = apply_current_season_features(test, history)
    v11 = apply_horizon_features(
        apply_career_features(add_v10_row_features(current), history), history
    )
    v11 = apply_v13_context_features(v11, history)
    del current
    add_v10_anchors(v11)
    add_v11_anchor(v11)
    p_state = load_predict(v11, "v11_state", model_dir, device)
    p_season = load_predict(v11, "v11_season", model_dir, device)
    print(f"V11 family complete: {time.time() - started:.1f}s")
    final = 0.25 * p_v5 + 0.25 * p_v10 + 0.15 * p_state + 0.35 * p_season

    # Optional V12 specialists are trained on the latest official train
    # seasons. The cold specialist is smoothly disabled as pitcher history
    # grows, so established pitchers stay close to the robust V11 ensemble.
    specialists = history.get("specialists")
    if specialists is not None:
        recent = load_predict(
            v11, str(specialists["recent_stem"]), model_dir, device
        )
        cold = load_predict(
            v11, str(specialists["cold_stem"]), model_dir, device
        )
        pitcher_n = pd.to_numeric(
            test["asof_pitcher_n"], errors="coerce"
        ).fillna(0).to_numpy(np.float64)
        cold_gate = 1.0 / (
            1.0 + np.exp(
                (pitcher_n - float(specialists["gate_center"]))
                / float(specialists["gate_scale"])
            )
        )
        final = (
            final
            + float(specialists["recent_weight"]) * (recent - final)
            + float(specialists["cold_weight"]) * cold_gate * (cold - final)
        )
        print(
            f"V12 specialists: recent={float(specialists['recent_weight']):.2f}, "
            f"cold={float(specialists['cold_weight']):.2f}"
        )
    # Optional fixed calibration is fitted only on an earlier official train
    # window and stored with the model. It never uses test labels or the test
    # distribution. Missing calibration keeps the original V11 predictions.
    calibration = history.get("calibration")
    if calibration is not None:
        clipped = np.clip(final, 1e-5, 1 - 1e-5)
        logits = np.log(clipped / (1.0 - clipped))
        final = 1.0 / (
            1.0 + np.exp(-(
                float(calibration["scale"]) * logits
                + float(calibration["bias"])
            ))
        )
        print(
            f"Fixed calibration: scale={float(calibration['scale']):.4f}, "
            f"bias={float(calibration['bias']):.4f}"
        )

    # Fixed best stack selected from forward validation only.  V13 is added
    # globally, while V14/V15 are mutually exclusive reliability specialists.
    best = history.get("best_stack")
    if best is not None:
        v13_prediction = load_predict_v13(
            v11, str(best["v13_stem"]), model_dir, device
        )
        v13_weight = float(best["v13_weight"])
        final = (1.0 - v13_weight) * final + v13_weight * v13_prediction
        print(f"Best stack V13 global weight={v13_weight:.2f}")

        v14_current = apply_v14_current_season_features(
            test, best["v14_feature_state"]
        )
        v14 = apply_horizon_features(
            apply_career_features(add_v10_row_features(v14_current), history), history
        )
        del v14_current
        add_v10_anchors(v14)
        add_v14_anchors(v14)
        true_model = load_predict(
            v14, str(best["v14_true_stem"]), model_dir, device
        )
        blend_model = load_predict(
            v14, str(best["v14_blend_stem"]), model_dir, device
        )
        anchor = v14["v14_true_prior_anchor"].to_numpy(np.float64)
        meta_weights = np.asarray(best["v14_meta_weights"], dtype=np.float64)
        if len(meta_weights) != 3 or not np.isclose(meta_weights.sum(), 1.0):
            raise ValueError("Invalid best-stack V14 meta weights")
        v14_meta = (
            meta_weights[0] * anchor
            + meta_weights[1] * true_model
            + meta_weights[2] * blend_model
        )
        season_n = pd.to_numeric(
            v14["v14_season_pitcher_n"], errors="coerce"
        ).fillna(0).to_numpy(np.float64)
        v14_gate = (
            (season_n >= float(best["v14_gate_lower"]))
            & (season_n <= float(best["v14_gate_upper"]))
        )
        v14_weight = float(best["v14_weight"])
        final[v14_gate] = (
            (1.0 - v14_weight) * final[v14_gate]
            + v14_weight * v14_meta[v14_gate]
        )
        print(
            f"Best stack V14 weight={v14_weight:.2f} "
            f"coverage={v14_gate.mean():.4f}"
        )

        v15_prediction = load_predict_v15(
            v14, str(best["v15_stem"]), model_dir, device
        )
        v15_gate = season_n > float(best["v15_gate_lower"])
        v15_weight = float(best["v15_weight"])
        final[v15_gate] = (
            (1.0 - v15_weight) * final[v15_gate]
            + v15_weight * v15_prediction[v15_gate]
        )
        print(
            f"Best stack V15 weight={v15_weight:.2f} "
            f"coverage={v15_gate.mean():.4f}"
        )
        del v14
    del v11

    pred_map = dict(zip(ids, np.clip(final, 1e-5, 1 - 1e-5)))
    sample[TARGET_COL] = sample[ID_COL].map(pred_map)
    if sample[TARGET_COL].isna().any():
        raise ValueError("Missing predictions after row_id merge")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sample.to_csv(out_path, index=False)
    print(
        f"Saved {out_path}: rows={len(sample):,}, mean={sample[TARGET_COL].mean():.6f}, "
        f"total={time.time() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
