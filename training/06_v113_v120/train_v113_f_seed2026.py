from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

import experiment_v112_ablation as v112


ROOT = Path(r"C:\Users\82109\Desktop\open")
OUTPUT = ROOT / "v113_f_specialist_seed2026.cbm"
REPORT = ROOT / "v113_f_specialist_seed2026.json"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    rows = v112.load_f_rows()
    state = v112.make_prior_f_state(rows, 2024)
    train_rows = rows.loc[rows["season"].eq(2024)].copy()
    features = v112.components.build_f_features(train_rows, state)
    matrix, categorical = v112.components.model_matrix(features, v112.F_SPEC)
    target = features[v112.TARGET].to_numpy(np.float64)
    started = time.perf_counter()
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=450,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=50.0,
        random_strength=1.0,
        random_seed=2026,
        allow_writing_files=False,
        verbose=100,
        thread_count=2,
        task_type="CPU",
    )
    model.fit(matrix, target, cat_features=categorical)
    model.save_model(str(OUTPUT))
    record = {
        "version": "v113_f_seed_ensemble_1",
        "seed": 2026,
        "rows": int(len(train_rows)),
        "target_rate": float(target.mean()),
        "trees": int(model.tree_count_),
        "features": int(len(model.feature_names_)),
        "fit_seconds": float(time.perf_counter() - started),
        "source_season": 2024,
        "target_season": 2025,
        "uses_test_data": False,
    }
    REPORT.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
