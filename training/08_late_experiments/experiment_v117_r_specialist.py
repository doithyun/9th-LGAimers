from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

import experiment_v112_ablation as v112


ROOT = Path(r"C:\Users\82109\Desktop\open")
TRAIN_PATH = ROOT / "data" / "train.csv"
OOF_PATH = ROOT / "v112_component_oof.csv"
ID = "row_id"
TARGET = "control_success"
SPECS = [
    {"name": "r_reg_d3_all", "kind": "reg", "depth": 3, "iterations": 350, "l2": 80.0, "seed": 117, "ids": True},
    {"name": "r_reg_d4_all", "kind": "reg", "depth": 4, "iterations": 300, "l2": 100.0, "seed": 117, "ids": True},
    {"name": "r_reg_d4_noids", "kind": "reg", "depth": 4, "iterations": 350, "l2": 100.0, "seed": 117, "ids": False},
    {"name": "r_clf_d4_noids", "kind": "clf", "depth": 4, "iterations": 300, "l2": 100.0, "seed": 117, "ids": False},
]


def brier(y, p):
    return float(np.mean((np.asarray(y, np.float64) - np.asarray(p, np.float64)) ** 2))


def bss(y, p):
    y = np.asarray(y, np.float64)
    return 100000.0 * (1.0 - brier(y, p) / (float(y.mean()) * (1.0 - float(y.mean()))))


def load_r() -> pd.DataFrame:
    columns = list(dict.fromkeys([ID, "season", "game_type", TARGET, *v112.components.RAW_NUMERIC, *v112.components.RAW_CATEGORICAL, *v112.components.ID_CATEGORICAL]))
    pieces = []
    for chunk in pd.read_csv(TRAIN_PATH, usecols=columns, chunksize=200_000, encoding="utf-8-sig", low_memory=False):
        keep = chunk["season"].isin([2022, 2023, 2024]) & chunk["game_type"].eq("R")
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
    rows = pd.concat(pieces, ignore_index=True)
    rows[ID] = rows[ID].astype(str)
    return rows


def prior_state(rows: pd.DataFrame, target_year: int) -> dict:
    prior = rows.loc[rows["season"].eq(target_year - 1)]
    global_rate = float(prior[TARGET].mean())
    state = {"version": "v117_prior_r_1", "source_season": target_year - 1, "target_season": target_year, "global_rate": global_rate}
    for entity in ("pitcher", "batter"):
        key = f"{entity}_id"
        grouped = prior.groupby(key, sort=True)[TARGET].agg(["count", "sum"]).reset_index()
        n = grouped["count"].to_numpy(np.float64)
        rate = (grouped["sum"].to_numpy(np.float64) + 120.0 * global_rate) / (n + 120.0)
        state[entity] = {str(k): (float(np.log1p(nn)), float(nn / (nn + 240.0)), float(rr - global_rate)) for k, nn, rr in zip(grouped[key], n, rate, strict=True)}
    return state


def model_matrix(features: pd.DataFrame, use_ids: bool):
    spec = dict(v112.F_SPEC)
    spec["use_ids"] = use_ids
    return v112.components.model_matrix(features, spec)


def fit_predict(spec: dict, train: pd.DataFrame, valid: pd.DataFrame):
    xt, cats = model_matrix(train, spec["ids"])
    xv, _ = model_matrix(valid, spec["ids"])
    params = dict(iterations=spec["iterations"], depth=spec["depth"], learning_rate=0.04, l2_leaf_reg=spec["l2"], random_strength=1.0, random_seed=spec["seed"], allow_writing_files=False, verbose=False, thread_count=4, task_type="CPU")
    started = time.perf_counter()
    if spec["kind"] == "clf":
        model = CatBoostClassifier(loss_function="Logloss", **params)
        model.fit(xt, train[TARGET].astype(int), cat_features=cats)
        pred = model.predict_proba(xv, thread_count=4)[:, 1]
    else:
        model = CatBoostRegressor(loss_function="RMSE", **params)
        model.fit(xt, train[TARGET].to_numpy(np.float64), cat_features=cats)
        pred = model.predict(xv, thread_count=4)
    return np.clip(np.asarray(pred, np.float64), 0.01, 0.99), time.perf_counter() - started


def main():
    rows = load_r()
    print("R rows", rows.groupby("season").size().to_dict(), flush=True)
    state23 = prior_state(rows, 2023)
    state24 = prior_state(rows, 2024)
    f23 = v112.components.build_f_features(rows.loc[rows["season"].eq(2023)].copy(), state23)
    f24 = v112.components.build_f_features(rows.loc[rows["season"].eq(2024)].copy(), state24)
    early = f23.loc[f23["game_month"].le(6)].copy()
    late = f23.loc[f23["game_month"].ge(7)].copy()
    comp = pd.read_csv(OOF_PATH)
    comp[ID] = comp[ID].astype(str)
    base = f24[[ID]].merge(comp.loc[comp["game_type"].eq("R"), [ID, TARGET, "game_month", "base", "r_signal"]], on=ID, validate="one_to_one")
    current = v112.components.apply_v95(base["base"].to_numpy(np.float64), base["r_signal"].to_numpy(np.float64), 0.45)
    predictions = pd.DataFrame({ID: f24[ID].astype(str)})
    reports = []
    for spec in SPECS:
        print("internal", spec["name"], flush=True)
        p_int, t_int = fit_predict(spec, early, late)
        print("forward", spec["name"], flush=True)
        p, t = fit_predict(spec, f23, f24)
        predictions[spec["name"]] = p
        row = {"candidate": spec["name"], "internal_bss": bss(late[TARGET], p_int), "expert_bss": bss(base[TARGET], p), "internal_seconds": t_int, "forward_seconds": t}
        y = base[TARGET].to_numpy(np.float64)
        for weight in (0.05, 0.10, 0.15, 0.20, 0.25, 0.35):
            final = (1.0 - weight) * current + weight * p
            row[f"blend_w{int(weight*100)}"] = bss(y, final)
        final = 0.85 * current + 0.15 * p
        for seg, mask in {"early": base["game_month"].le(6), "mid": base["game_month"].between(7,8), "late": base["game_month"].ge(9)}.items():
            row[f"w15_{seg}"] = bss(y[mask], final[mask])
        reports.append(row)
        pd.DataFrame(reports).to_csv(ROOT / "v117_r_specialist_report.csv", index=False)
        predictions.to_csv(ROOT / "v117_r_specialist_predictions.csv", index=False)
    print(pd.DataFrame(reports).sort_values("blend_w15", ascending=False).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
