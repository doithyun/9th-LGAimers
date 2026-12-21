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
torch.set_num_threads(int(os.environ.get("V111_TORCH_THREADS", "2")))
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



def v24c_add_compact_features(rows, base_prediction):
    probability = np.clip(np.asarray(base_prediction, dtype=np.float64), 1e-5, 1 - 1e-5)
    logit = np.log(probability / (1 - probability))
    pitcher_n = pd.to_numeric(rows["asof_pitcher_n"], errors="coerce").fillna(0).clip(lower=0)
    output = pd.DataFrame(index=rows.index)
    output["pred_logit_x_game_f"] = logit * rows["game_type"].astype(str).eq("F").to_numpy(np.float64)
    output["pred_logit_x_pitcher_rel500"] = logit * (pitcher_n / (pitcher_n + 500.0)).to_numpy(np.float64)
    output["pred_logit_x_log_pitcher_n"] = logit * np.log1p(pitcher_n).to_numpy(np.float64)
    output["pred_logit_x_three_ball"] = logit * rows["balls_before"].eq(3).to_numpy(np.float64)
    output["pred_logit_x_two_strike"] = logit * rows["strikes_before"].eq(2).to_numpy(np.float64)
    output["pred_logit_x_full_count"] = logit * (
        rows["balls_before"].eq(3) & rows["strikes_before"].eq(2)
    ).to_numpy(np.float64)
    return output


def v24c_row_matrix(rows, base_prediction, state):
    probability = np.clip(np.asarray(base_prediction, dtype=np.float64), 1e-5, 1 - 1e-5)
    logit = np.log(probability / (1 - probability))
    numeric_columns = state["numeric_columns"].astype(str).tolist()
    numeric = rows.reindex(columns=numeric_columns).apply(pd.to_numeric, errors="coerce")
    compact = v24c_add_compact_features(rows, base_prediction)
    for column in compact.columns:
        if column in numeric_columns:
            numeric[column] = compact[column]
    medians = pd.Series(state["numeric_medians"], index=numeric_columns)
    means = pd.Series(state["numeric_means"], index=numeric_columns)
    stds = pd.Series(state["numeric_stds"], index=numeric_columns)
    numeric = ((numeric.fillna(medians) - means) / stds).clip(-8, 8)

    categories = pd.DataFrame({
        "game_type": rows["game_type"].astype(str),
        "top_bottom": rows["top_bottom"].astype(str),
        "base_state": rows["base_state"].astype(str),
        "count_state": rows["balls_before"].astype(str) + "_" + rows["strikes_before"].astype(str),
        "pitcher_team": rows["pitcher_team_id"].astype(str),
        "batter_team": rows["batter_team_id"].astype(str),
    }, index=rows.index)
    dummy_columns = state["dummy_columns"].astype(str).tolist()
    dummies = pd.get_dummies(categories, dtype=np.float64).reindex(
        columns=dummy_columns, fill_value=0.0
    )
    raw_matrix = np.column_stack([
        np.ones(len(rows), dtype=np.float64),
        probability,
        logit,
        numeric.to_numpy(np.float64),
        dummies.to_numpy(np.float64),
    ])
    matrix = (raw_matrix - state["matrix_means"]) / state["matrix_stds"]
    return matrix


def apply_v24c_row_residual(rows, base_prediction, model_dir):
    path = os.path.join(model_dir, "v24_compact_only_state.npz")
    with np.load(path, allow_pickle=False) as loaded:
        state = {key: loaded[key] for key in loaded.files}
    matrix = v24c_row_matrix(rows, base_prediction, state)
    correction = matrix @ state["coef"]
    correction = np.clip(correction, -float(state["correction_clip"][0]), float(state["correction_clip"][0]))
    result = np.clip(
        np.asarray(base_prediction, dtype=np.float64)
        + float(state["scale"][0]) * correction,
        1e-5,
        1 - 1e-5,
    )
    print(f"V24 compact-only residual: scale={float(state['scale'][0]):.2f}")
    return result



def apply_v30_forward_residual(rows, current_prediction, model_dir):
    import importlib.util
    import json
    import sys
    import joblib
    from catboost import CatBoostRegressor
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    with open(os.path.join(model_dir, "v30_metadata.json"), "r", encoding="utf-8") as file:
        metadata = json.load(file)
    spec14 = importlib.util.spec_from_file_location(
        "v30_packaged_v14", os.path.join(model_dir, "v14_features.py")
    )
    module14 = importlib.util.module_from_spec(spec14)
    spec14.loader.exec_module(module14)
    spec27 = importlib.util.spec_from_file_location(
        "v30_packaged_v27", os.path.join(model_dir, "v27_features.py")
    )
    module27 = importlib.util.module_from_spec(spec27)
    spec27.loader.exec_module(module27)
    spec28 = importlib.util.spec_from_file_location(
        "v30_packaged_v28", os.path.join(model_dir, "v28_features.py")
    )
    module28 = importlib.util.module_from_spec(spec28)
    spec28.loader.exec_module(module28)
    spec30 = importlib.util.spec_from_file_location(
        "v30_packaged_features", os.path.join(model_dir, "v30_features.py")
    )
    module30 = importlib.util.module_from_spec(spec30)
    spec30.loader.exec_module(module30)
    season_state = joblib.load(os.path.join(model_dir, "v30_current_season_state.joblib"))
    trackman_state = module27.load_trackman_state(
        os.path.join(model_dir, "v30_trackman_state_2024.npz")
    )
    forward_state = joblib.load(os.path.join(model_dir, "v30_forward_state_2025.joblib"))
    enriched = module14.apply_v14_inference_features(rows, season_state)
    features = module28.build_v28_row_features(enriched, trackman_state)
    features = module30.transform_v30(features, forward_state)
    features = module30.ensure_v30_schema(
        features, metadata["feature_columns"], metadata["cat_columns"]
    )
    anchor = module30.make_v30_anchor(features, float(forward_state["global_rate"]))
    model = CatBoostRegressor()
    model.load_model(os.path.join(model_dir, "v30_residual.cbm"))
    residual = model.predict(features, thread_count=2)
    expert = np.clip(
        anchor + float(metadata["residual_scale"]) * residual, 1e-5, 1-1e-5
    )
    weight = float(metadata["blend_weight"])
    base = np.asarray(current_prediction, dtype=np.float64)
    result = np.clip(base + weight * (expert - base), 1e-5, 1-1e-5)
    print("V30 forward residual applied")
    return result



def apply_v80_replacement(rows, current_prediction, model_dir):
    import importlib
    import json
    import os
    import sys

    import joblib
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier, CatBoostRegressor

    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    with open(os.path.join(model_dir, "v80_metadata.json"), "r", encoding="utf-8") as file:
        metadata = json.load(file)

    module14 = importlib.import_module("v14_features")
    module30 = importlib.import_module("v30_features")
    module32 = importlib.import_module("v32_features")
    module33 = importlib.import_module("v33_features")
    module34 = importlib.import_module("v34_features")
    module41 = importlib.import_module("v41_features")
    module79 = importlib.import_module("v79_features")
    module80 = importlib.import_module("v80_targets")

    season_state = joblib.load(
        os.path.join(model_dir, "v80_current_season_state.joblib")
    )
    state30 = joblib.load(
        os.path.join(model_dir, "v80_forward_state_2025.joblib")
    )
    state32 = module32.load_v32_state(
        os.path.join(model_dir, "v80_state32_2025.npz")
    )
    state33 = module33.load_v33_state(
        os.path.join(model_dir, "v80_state33_2025.npz")
    )
    mechanics_state = joblib.load(
        os.path.join(model_dir, "v80_mechanics_state_2025.joblib")
    )
    cause_state = joblib.load(
        os.path.join(model_dir, "v80_cause_prior_state_2025.joblib")
    )

    # All fitted states use official 2019--2024 data only.  Every operation on
    # evaluation rows is row-local and invariant to test order/chunking.
    enriched = module14.apply_v14_inference_features(rows, season_state)
    common = module32.build_v32_row_features(enriched, state32)
    common = pd.concat(
        [common, module33.transform_v33(common, state33)], axis=1
    )
    common = module30.transform_v30(common, state30)
    global_rate = float(state30["global_rate"])
    anchor30 = module30.make_v30_anchor(common, global_rate)
    common, dynamic_anchor = module34.build_v34_anchor_features(common, global_rate)
    common, v41_anchor = module41.add_v41_offset_features(
        common, anchor30, dynamic_anchor
    )
    features = module32.select_v32_features(common)
    cause_anchors = module80.build_cause_anchors(enriched, cause_state)
    features = pd.concat(
        [
            features,
            module80.anchor_feature_frame(cause_anchors, features.index),
            module79.transform_v79(features, mechanics_state),
        ],
        axis=1,
    )

    direct_features = module41.ensure_v41_schema(
        features, metadata["base_feature_columns"], metadata["base_cat_columns"]
    )
    direct_model = CatBoostClassifier()
    direct_model.load_model(os.path.join(model_dir, "v80_v41_offset.cbm"))
    direct_raw = np.asarray(
        direct_model.predict(direct_features, prediction_type="RawFormulaVal", thread_count=2),
        np.float64,
    ).reshape(-1)
    v41_anchor = np.clip(np.asarray(v41_anchor, np.float64), 0.02, 0.98)
    v41_logit = np.log(v41_anchor) - np.log1p(-v41_anchor)
    direct_logit = np.clip(
        v41_logit + float(metadata["v41_temperature"]) * direct_raw,
        -20.0, 20.0,
    )
    direct = 1.0 / (1.0 + np.exp(-direct_logit))

    anchor_hazards = np.asarray(cause_anchors["hazards"], np.float64)
    hazard = np.empty_like(anchor_hazards)
    for position, stage in enumerate(metadata["stage_order"]):
        stage_features = module41.ensure_v41_schema(
            features,
            metadata["stage_feature_columns"][stage],
            metadata["stage_cat_columns"][stage],
        )
        model = CatBoostClassifier()
        model.load_model(os.path.join(model_dir, f"v80_cause_{stage}.cbm"))
        correction = np.asarray(
            model.predict(stage_features, prediction_type="RawFormulaVal", thread_count=2),
            np.float64,
        ).reshape(-1)
        calibration = metadata["stage_calibration"]["stages"][stage]
        anchor = np.clip(anchor_hazards[:, position], 1e-5, 1.0 - 1e-5)
        anchor_logit = np.log(anchor) - np.log1p(-anchor)
        value = np.clip(
            anchor_logit
            + float(calibration["temperature"]) * correction
            + float(calibration["bias"]),
            -20.0, 20.0,
        )
        hazard[:, position] = 1.0 / (1.0 + np.exp(-value))

    cause_success = np.prod(1.0 - hazard, axis=1)
    anchor_success = np.asarray(cause_anchors["states"], np.float64)[:, 0]
    cause_success = np.clip(cause_success, 1e-5, 1.0 - 1e-5)
    anchor_success = np.clip(anchor_success, 1e-5, 1.0 - 1e-5)
    cause_delta = np.clip(
        (np.log(cause_success) - np.log1p(-cause_success))
        - (np.log(anchor_success) - np.log1p(-anchor_success)),
        -0.35, 0.35,
    )
    direct_for_logit = np.clip(direct, 0.02, 0.98)
    expert_logit = np.clip(
        (np.log(direct_for_logit) - np.log1p(-direct_for_logit))
        + float(metadata["alpha"]) * cause_delta,
        -20.0, 20.0,
    )
    expert = 1.0 / (1.0 + np.exp(-expert_logit))


    base = np.asarray(current_prediction, dtype=np.float64)
    fixed_weight = float(metadata["blend_weight"])
    result = np.clip(
        base + fixed_weight * (expert - base), 1e-5, 1.0 - 1e-5
    )

    # V85 w40 symmetric: the actual leaderboard-best recent profile.
    current_n = pd.to_numeric(
        features["v14_season_pitcher_n"], errors="coerce"
    ).fillna(0.0).to_numpy(np.float64)
    recent_delta = pd.to_numeric(
        features["v32_recent200_control_delta"], errors="coerce"
    ).fillna(0.0).to_numpy(np.float64)
    recent_signal = np.where(
        current_n >= 1200.0,
        np.clip(recent_delta, -0.12, 0.12),
        0.0,
    )
    recent_correction = -0.27466459492740136 * recent_signal
    result = np.clip(result + recent_correction, 1e-5, 1.0 - 1e-5)
    print("V85 recent200 symmetric correction applied")
    print("V80 replacement applied")
    return result




def apply_v111_safe_stack(rows, current_prediction, model_dir):
    import importlib
    import json
    import os

    import joblib
    import numpy as np
    from catboost import CatBoostRegressor

    module111 = importlib.import_module("v111_components")
    with open(os.path.join(model_dir, "v111_metadata.json"), "r", encoding="utf-8") as file:
        metadata = json.load(file)
    base = np.asarray(current_prediction, dtype=np.float64)
    result = base.copy()
    game_type = rows["game_type"].astype(str).to_numpy()

    r_mask = game_type == "R"
    if r_mask.any():
        v95_state = joblib.load(
            os.path.join(model_dir, "v111_v95_state_2025.joblib")
        )
        r_rows = rows.loc[r_mask].copy()
        signal = module111.v95_transform(
            r_rows,
            v95_state,
            float(metadata["v95"]["current_strength"]),
            float(metadata["v95"]["context_gate"]),
        )
        result[r_mask] = module111.apply_v95(
            base[r_mask], signal, float(metadata["v95"]["scale"])
        )

    f_mask = game_type == "F"
    if f_mask.any():
        prior_f = joblib.load(
            os.path.join(model_dir, "v111_prior_f_state_2025.joblib")
        )
        f_features = module111.build_f_features(rows.loc[f_mask].copy(), prior_f)
        matrix, _ = module111.model_matrix(f_features, metadata["v91"]["spec"])
        specialist = CatBoostRegressor()
        specialist.load_model(
            os.path.join(model_dir, "v111_f_specialist_2025.cbm")
        )
        expert = np.clip(
            np.asarray(specialist.predict(matrix, thread_count=2), dtype=np.float64),
            0.01,
            0.99,
        )
        seed_ensemble = metadata.get("v113_f_seed_ensemble")
        if seed_ensemble is not None:
            extra_model = CatBoostRegressor()
            extra_model.load_model(
                os.path.join(model_dir, str(seed_ensemble["model_file"]))
            )
            extra_prediction = np.clip(
                np.asarray(
                    extra_model.predict(matrix, thread_count=2),
                    dtype=np.float64,
                ),
                0.01,
                0.99,
            )
            extra_weight = float(seed_ensemble["extra_weight"])
            expert = np.clip(
                (1.0 - extra_weight) * expert
                + extra_weight * extra_prediction,
                0.01,
                0.99,
            )
        noid_config = metadata.get("v120_noid_gate")
        if noid_config:
            noid_spec = dict(metadata["v91"]["spec"])
            noid_spec["use_ids"] = False
            noid_matrix, _ = module111.model_matrix(f_features, noid_spec)
            noid_expert = np.zeros(len(f_features), dtype=np.float64)
            for model_config in noid_config["models"]:
                noid_model = CatBoostRegressor()
                noid_model.load_model(
                    os.path.join(model_dir, model_config["file"])
                )
                noid_expert += float(model_config["weight"]) * np.clip(
                    np.asarray(
                        noid_model.predict(noid_matrix, thread_count=2),
                        dtype=np.float64,
                    ),
                    0.01,
                    0.99,
                )
            month = pd.to_numeric(
                rows.loc[f_mask, "game_month"], errors="coerce"
            ).fillna(9).to_numpy(np.float64)
            gate = np.where(
                month <= 6,
                float(noid_config["early_weight"]),
                np.where(
                    month <= 8,
                    float(noid_config["mid_weight"]),
                    float(noid_config["late_weight"]),
                ),
            )
            expert = np.clip(
                (1.0 - gate) * expert + gate * noid_expert,
                0.01,
                0.99,
            )
        weight = float(metadata["v91"]["blend_weight"])
        result[f_mask] = np.clip(
            (1.0 - weight) * base[f_mask] + weight * expert,
            0.01,
            0.99,
        )
    print("V211 V121+V113 F seed union applied")
    return result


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


def _v230_hook(rows, prediction, model_dir):
    import importlib
    import sys as _sys

    if model_dir not in _sys.path:
        _sys.path.insert(0, model_dir)
    return importlib.import_module("v230_level").apply_v230_level(
        rows, prediction, model_dir)


apply_v230_level = _v230_hook


def _p10_hook(rows, prediction, model_dir):
    import importlib
    import sys as _sys

    if model_dir not in _sys.path:
        _sys.path.insert(0, model_dir)
    return importlib.import_module("p10_regime_upshift").apply_p10_regime_upshift(
        rows, prediction, model_dir)


apply_p10_regime_upshift = _p10_hook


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
        print(f"Best stack V14 weight={v14_weight:.2f}")

        v15_prediction = load_predict_v15(
            v14, str(best["v15_stem"]), model_dir, device
        )
        v15_gate = season_n > float(best["v15_gate_lower"])
        v15_weight = float(best["v15_weight"])
        final[v15_gate] = (
            (1.0 - v15_weight) * final[v15_gate]
            + v15_weight * v15_prediction[v15_gate]
        )
        print(f"Best stack V15 weight={v15_weight:.2f}")
        del v14
    del v11
    final = apply_v24c_row_residual(test, final, model_dir)
    final = apply_v30_forward_residual(test, final, model_dir)
    final = apply_v80_replacement(test, final, model_dir)
    final = apply_v111_safe_stack(test, final, model_dir)

    final = apply_v230_level(test, final, model_dir)
    final = apply_p10_regime_upshift(test, final, model_dir)
    pred_map = dict(zip(ids, np.clip(final, 1e-5, 1 - 1e-5)))
    sample[TARGET_COL] = sample[ID_COL].map(pred_map)
    if sample[TARGET_COL].isna().any():
        raise ValueError("Missing predictions after row_id merge")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sample.to_csv(out_path, index=False)
    print(f"Saved {out_path}: rows={len(sample):,}, total={time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
