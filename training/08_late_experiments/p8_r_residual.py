"""Frozen R residual expert using official training data and current-row fields only."""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

import v111_components as components


_CACHE = None


def _load(model_dir: str):
    global _CACHE
    if _CACHE is None:
        config_path = os.path.join(model_dir, "p8_r_residual.json")
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        state = joblib.load(os.path.join(model_dir, config["state"]))
        model = CatBoostRegressor()
        model.load_model(os.path.join(model_dir, config["model"]))
        _CACHE = config, state, model
    return _CACHE


def _logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(values) - np.log1p(-values)


def apply_p8_r_residual(rows, prediction, model_dir):
    prediction = np.asarray(prediction, np.float64).copy()
    if not len(prediction):
        return prediction

    config, state, model = _load(model_dir)
    month = pd.to_numeric(rows["game_month"], errors="coerce").fillna(0).to_numpy()
    is_r = rows["game_type"].astype(str).to_numpy() == "R"
    active = is_r & np.isin(month, np.asarray(config["active_months"], dtype=int))
    positions = np.flatnonzero(active)
    if not len(positions):
        return prediction

    current_rows = rows.iloc[positions].copy()
    features = components.build_f_features(current_rows, state)
    layout = dict(config["layout"])
    matrix, _ = components.model_matrix(features, layout)

    base = prediction[positions]
    base_logit = _logit(base)
    matrix["p1_base"] = base
    matrix["base_logit"] = base_logit
    matrix["base_uncertainty"] = base * (1.0 - base)
    matrix["base_distance_sq"] = base_logit ** 2
    matrix["pitcher_recent_delta"] = (
        pd.to_numeric(
            features["asof_pitcher_prev5_game_success_rate"], errors="coerce"
        )
        - pd.to_numeric(features["asof_pitcher_success_rate"], errors="coerce")
    )
    matrix = matrix.reindex(columns=config["feature_order"])

    correction = np.asarray(model.predict(matrix, thread_count=6), np.float64)
    correction -= float(config["correction_center"])
    correction = np.clip(
        correction,
        -float(config["correction_clip"]),
        float(config["correction_clip"]),
    )
    delta = float(config["scale"]) * correction
    prediction[positions] = np.clip(base + delta, 1e-5, 1.0 - 1e-5)
    print(
        f"P8 R residual: rows={len(positions):,} scale={float(config['scale']):.3f} "
        f"mean_delta={float(delta.mean()):+.7f}"
    )
    return prediction
