"""Row-independent 2025 improvement adapter for regular-season pitchers."""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd


_CACHE = None


def _load(model_dir: str):
    global _CACHE
    if _CACHE is None:
        with open(
            os.path.join(model_dir, "p10_regime_upshift.json"), encoding="utf-8"
        ) as handle:
            config = json.load(handle)
        state = joblib.load(os.path.join(model_dir, config["state"]))
        _CACHE = config, state
    return _CACHE


def apply_p10_regime_upshift(rows, prediction, model_dir):
    prediction = np.asarray(prediction, np.float64).copy()
    if not len(prediction):
        return prediction

    config, state = _load(model_dir)
    global_rate = float(state["global_rate"])
    pitcher_state = state["pitcher"]
    prior = np.asarray(
        [
            global_rate
            + float(pitcher_state.get(str(value), (0.0, 0.0, 0.0))[2])
            for value in rows["pitcher_id"]
        ],
        dtype=np.float64,
    )
    current = pd.to_numeric(
        rows["asof_pitcher_success_rate"], errors="coerce"
    ).to_numpy(np.float64)
    current = np.where(np.isfinite(current), current, prior)
    current_n = (
        pd.to_numeric(rows["asof_pitcher_n"], errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0)
        .to_numpy(np.float64)
    )

    reliability = current_n / (current_n + float(config["current_strength"]))
    improvement = np.clip(
        current - prior, 0.0, float(config["max_rate_improvement"])
    )
    correction = np.minimum(
        float(config["alpha"]) * reliability * improvement,
        float(config["max_probability_correction"]),
    )
    is_r = rows["game_type"].astype(str).to_numpy() == "R"
    prediction[is_r] = np.clip(
        prediction[is_r] + correction[is_r], 1e-5, 1.0 - 1e-5
    )
    print("P10 frozen prior-to-current R improvement adapter applied")
    return prediction
