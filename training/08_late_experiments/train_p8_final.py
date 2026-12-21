from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from catboost import CatBoostRegressor

import experiment_p8_r_group_tuning as p8
import experiment_v117_r_specialist as v117


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "_p8_artifacts"
MODEL_NAME = "p8_r_residual.cbm"
STATE_NAME = "p8_r_prior_state_2025.joblib"
CONFIG_NAME = "p8_r_residual.json"

SPEC = {
    "name": "r_res_d4_l800",
    "depth": 4,
    "iterations": 90,
    "l2": 800.0,
    "learning_rate": 0.03,
    "seed": 8104,
}


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)

    # The 2024 feature matrix uses only 2023 frozen R history plus each
    # current row.  p1_base is the exact P1 prediction for the same row.
    features = p8.load_features()
    matrix, categorical = p8.matrix(features)
    target = (
        features[p8.TARGET].to_numpy(np.float64)
        - features["p1_base"].to_numpy(np.float64)
    )

    model = p8.make_model(SPEC)
    model.fit(matrix, target, cat_features=categorical)
    fitted = np.asarray(model.predict(matrix, thread_count=6), np.float64)
    correction_center = float(fitted.mean())
    model.save_model(str(OUTPUT / MODEL_NAME))

    # The inference state is frozen entirely from official 2024 R labels.
    rows = v117.load_r()
    inference_state = v117.prior_state(rows, 2025)
    joblib.dump(inference_state, OUTPUT / STATE_NAME, compress=3)

    config = {
        "version": "p8_r_residual_1",
        "model": MODEL_NAME,
        "state": STATE_NAME,
        "feature_order": list(matrix.columns),
        "categorical": categorical,
        "layout": {
            "use_prior_f": True,
            "use_tm": False,
            "use_ids": False,
        },
        "correction_center": correction_center,
        "correction_clip": 0.05,
        "scale": 0.10,
        "active_months": [4, 5, 6, 9, 10],
        "inactive_months": [7, 8],
        "train_season": 2024,
        "prior_source_season": 2024,
        "train_rows": int(len(features)),
        "target_mean": float(target.mean()),
        "fitted_correction_mean": correction_center,
        "uses_test_distribution": False,
        "uses_other_test_rows": False,
        "uses_test_labels": False,
    }
    (OUTPUT / CONFIG_NAME).write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(config, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
