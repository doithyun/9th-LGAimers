from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

import experiment_v112_ablation as v112


ROOT = Path(r"C:\Users\82109\Desktop\open")
OUT_D4 = ROOT / "v120_f_noids_d4_2025.cbm"
OUT_D5 = ROOT / "v120_f_noids_d5_2025.cbm"
OUT_REPORT = ROOT / "v120_final_training_report.json"
TARGET = "control_success"


SPECS = {
    "d4": {"iterations": 500, "depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 60.0, "random_strength": 1.0, "random_seed": 2026},
    "d5": {"iterations": 400, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 100.0, "random_strength": 1.0, "random_seed": 2026},
}


def main():
    rows = v112.load_f_rows()
    # Train 2024 rows with their 2023 prior, mirroring validation.  Inference
    # uses the already-packaged 2025 state built from official 2024 labels.
    state = v112.make_prior_f_state(rows, 2024)
    features = v112.components.build_f_features(rows.loc[rows["season"].eq(2024)].copy(), state)
    layout = dict(v112.F_SPEC)
    layout["use_ids"] = False
    x, cats = v112.components.model_matrix(features, layout)
    y = features[TARGET].to_numpy(np.float64)
    report = {"rows": len(features), "target_rate": float(y.mean()), "features": x.shape[1], "uses_ids": False, "models": {}}
    for name, spec in SPECS.items():
        print("train", name, flush=True)
        model = CatBoostRegressor(loss_function="RMSE", allow_writing_files=False, verbose=100, thread_count=4, task_type="CPU", **spec)
        started = time.perf_counter()
        model.fit(x, y, cat_features=cats)
        path = OUT_D4 if name == "d4" else OUT_D5
        model.save_model(path)
        report["models"][name] = {**spec, "fit_seconds": time.perf_counter() - started, "tree_count": model.tree_count_, "path": path.name}
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
