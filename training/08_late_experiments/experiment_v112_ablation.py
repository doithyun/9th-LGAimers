from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


ROOT = Path(r"C:\Users\82109\Desktop\open")
TRAIN_PATH = ROOT / "data" / "train.csv"
ALIGNED_PATH = (
    ROOT
    / "_inspect_v85_colab"
    / "baseball_v85_fixed"
    / "v26_aligned_mechanics_2019_2024.csv"
)
OOF_PATH = (
    ROOT
    / "_inspect_v85_colab"
    / "baseball_v85_fixed"
    / "artifacts"
    / "v85_validation_predictions.csv"
)
COMPONENT_DIR = ROOT / "_inspect_v111_train"
sys.path.insert(0, str(COMPONENT_DIR))
import v111_components as components  # noqa: E402


ID = "row_id"
TARGET = "control_success"
F_SPEC = {
    "name": "hier_prior_ids_d4",
    "use_prior_f": True,
    "use_tm": False,
    "use_ids": True,
    "iterations": 450,
    "depth": 4,
    "learning_rate": 0.03,
    "l2_leaf_reg": 50.0,
    "random_strength": 1.0,
    "random_seed": 91,
}
V95_TYPE_STRENGTH = 80.0
V95_CONTEXT_STRENGTH = 80.0
V95_CURRENT_STRENGTH = 160.0
V95_CONTEXT_GATE = 30.0


def brier_skill(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    rate = float(y.mean())
    reference = rate * (1.0 - rate)
    return max(0.0, 100000.0 * (1.0 - float(np.mean((p - y) ** 2)) / reference))


def make_prior_f_state(source: pd.DataFrame, target_season: int) -> dict:
    source_season = int(target_season) - 1
    prior = source.loc[source["season"].eq(source_season)]
    if prior.empty or not prior["game_type"].eq("F").all():
        raise RuntimeError(f"Missing {source_season} F history")
    global_rate = float(prior[TARGET].mean())
    output: dict = {
        "version": "v112_prior_f_validation_1",
        "source_season": source_season,
        "target_season": target_season,
        "global_rate": global_rate,
    }
    for entity in ("pitcher", "batter"):
        key = f"{entity}_id"
        grouped = prior.groupby(key, sort=True)[TARGET].agg(["count", "sum"]).reset_index()
        count = grouped["count"].to_numpy(np.float64)
        smooth = (grouped["sum"].to_numpy(np.float64) + 80.0 * global_rate) / (
            count + 80.0
        )
        output[entity] = {
            str(value): (
                float(np.log1p(n_value)),
                float(n_value / (n_value + 160.0)),
                float(rate - global_rate),
            )
            for value, n_value, rate in zip(grouped[key], count, smooth, strict=True)
        }
    return output


def load_f_rows() -> pd.DataFrame:
    columns = list(
        dict.fromkeys(
            [
                ID,
                "season",
                "game_type",
                TARGET,
                *components.RAW_NUMERIC,
                *components.RAW_CATEGORICAL,
                *components.ID_CATEGORICAL,
            ]
        )
    )
    pieces = []
    for chunk in pd.read_csv(
        TRAIN_PATH,
        usecols=columns,
        chunksize=200_000,
        encoding="utf-8-sig",
        low_memory=False,
    ):
        keep = chunk["season"].isin([2022, 2023, 2024]) & chunk["game_type"].eq("F")
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
    return pd.concat(pieces, ignore_index=True)


def train_predict_f(rows: pd.DataFrame) -> tuple[pd.Series, dict]:
    train_state = make_prior_f_state(rows, 2023)
    validation_state = make_prior_f_state(rows, 2024)
    train_rows = rows.loc[rows["season"].eq(2023)].copy()
    validation_rows = rows.loc[rows["season"].eq(2024)].copy()
    train_features = components.build_f_features(train_rows, train_state)
    validation_features = components.build_f_features(validation_rows, validation_state)
    x_train, categorical = components.model_matrix(train_features, F_SPEC)
    x_validation, _ = components.model_matrix(validation_features, F_SPEC)
    y_train = train_features[TARGET].to_numpy(np.float64)
    started = time.perf_counter()
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=F_SPEC["iterations"],
        depth=F_SPEC["depth"],
        learning_rate=F_SPEC["learning_rate"],
        l2_leaf_reg=F_SPEC["l2_leaf_reg"],
        random_strength=F_SPEC["random_strength"],
        random_seed=F_SPEC["random_seed"],
        allow_writing_files=False,
        verbose=100,
        thread_count=2,
        task_type="CPU",
    )
    model.fit(x_train, y_train, cat_features=categorical)
    prediction = np.clip(model.predict(x_validation, thread_count=2), 0.01, 0.99)
    diagnostics = {
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_rate": float(y_train.mean()),
        "fit_seconds": time.perf_counter() - started,
        "tree_count": model.tree_count_,
    }
    return pd.Series(prediction, index=validation_rows[ID].astype(str)), diagnostics


def normalise_pitch_type(values: pd.Series) -> np.ndarray:
    text = values.fillna("other").astype(str).str.lower()
    return np.select(
        [text.str.contains("fast"), text.str.contains("break"), text.str.contains("off")],
        list(components.V95_TYPES[:3]),
        default="other",
    )


def build_v95_state(source_season: int) -> tuple[dict, dict]:
    context = pd.read_csv(
        TRAIN_PATH,
        usecols=[ID, "balls_before", "strikes_before", "pitcher_id", TARGET],
        encoding="utf-8-sig",
        low_memory=False,
    )
    context[ID] = context[ID].astype(str)
    aligned = pd.read_csv(
        ALIGNED_PATH,
        usecols=[ID, "season", "pitcher_id", "pitch_type_group", TARGET],
        low_memory=False,
    )
    aligned[ID] = aligned[ID].astype(str)
    prior = aligned.loc[aligned["season"].eq(source_season)].copy()
    official = context.set_index(ID)[["pitcher_id", TARGET]].reindex(prior[ID])
    target_delta = np.abs(
        official[TARGET].to_numpy(np.float64) - prior[TARGET].to_numpy(np.float64)
    )
    pitcher_match = (
        official["pitcher_id"].astype(str).to_numpy()
        == prior["pitcher_id"].astype(str).to_numpy()
    )
    if target_delta.max(initial=0.0) != 0.0 or not pitcher_match.all():
        raise RuntimeError("Aligned data disagrees with official train")

    prior["pitch_type"] = normalise_pitch_type(prior["pitch_type_group"])
    prior = prior.merge(
        context[[ID, "balls_before", "strikes_before"]],
        on=ID,
        how="left",
        validate="one_to_one",
    )
    prior["count_state"] = (
        prior["balls_before"].fillna(0).clip(0, 3) * 3
        + prior["strikes_before"].fillna(0).clip(0, 2)
    ).astype(int)
    pitchers = np.asarray(sorted(prior["pitcher_id"].astype(str).unique()), dtype=str)
    pmap = {value: position for position, value in enumerate(pitchers)}
    tmap = {value: position for position, value in enumerate(components.V95_TYPES)}
    p = prior["pitcher_id"].astype(str).map(pmap).to_numpy(int)
    t = prior["pitch_type"].map(tmap).fillna(3).to_numpy(int)
    c = prior["count_state"].to_numpy(int)
    y = prior[TARGET].to_numpy(np.float64)
    count = np.zeros((len(pitchers), len(components.V95_TYPES)), np.float64)
    success = np.zeros_like(count)
    context_count = np.zeros((len(pitchers), 12, len(components.V95_TYPES)), np.float64)
    np.add.at(count, (p, t), 1.0)
    np.add.at(success, (p, t), y)
    np.add.at(context_count, (p, c, t), 1.0)
    pitcher_count = count.sum(axis=1)
    pitcher_success = success.sum(axis=1)
    global_type = (success.sum(axis=0) + 1.0) / (count.sum(axis=0) + 2.0)
    overall = (pitcher_success + 200.0 * float(y.mean())) / (pitcher_count + 200.0)
    prior_rate = 0.72 * overall[:, None] + 0.28 * global_type[None, :]
    type_rate = (success + V95_TYPE_STRENGTH * prior_rate) / (
        count + V95_TYPE_STRENGTH
    )
    global_mix = (count.sum(axis=0) + 1.0) / (
        count.sum() + len(components.V95_TYPES)
    )
    pitch_mix = (count + 80.0 * global_mix) / (pitcher_count[:, None] + 80.0)
    context_mix = (
        context_count + V95_CONTEXT_STRENGTH * pitch_mix[:, None, :]
    ) / (context_count.sum(axis=2, keepdims=True) + V95_CONTEXT_STRENGTH)
    state = {
        "pitchers": pitchers,
        "pmap": pmap,
        "count": count,
        "type_rate": type_rate,
        "pmix": pitch_mix,
        "context_mix": context_mix,
        "context_n": context_count.sum(axis=2),
        "overall": overall,
        "global_mix": global_mix,
        "global_rate": float(y.mean()),
    }
    return state, {"source_rows": len(prior), "pitchers": len(pitchers)}


def evaluate_profile(frame: pd.DataFrame, prediction: np.ndarray, label: str) -> list[dict]:
    output = []
    masks = {
        "full": np.ones(len(frame), bool),
        "R": frame["game_type"].eq("R").to_numpy(),
        "F": frame["game_type"].eq("F").to_numpy(),
        "mar_jun": frame["game_month"].le(6).to_numpy(),
        "jul_aug": frame["game_month"].between(7, 8).to_numpy(),
        "sep_plus": frame["game_month"].ge(9).to_numpy(),
    }
    y = frame[TARGET].to_numpy(np.float64)
    for segment, mask in masks.items():
        output.append(
            {
                "profile": label,
                "segment": segment,
                "rows": int(mask.sum()),
                "score": brier_skill(y[mask], prediction[mask]),
                "brier": float(np.mean((prediction[mask] - y[mask]) ** 2)),
            }
        )
    return output


def main() -> None:
    print("Load V85 2024 OOF and official validation rows", flush=True)
    oof = pd.read_csv(OOF_PATH)
    needed = list(
        dict.fromkeys(
            [
                ID,
                "season",
                "game_type",
                TARGET,
                "game_month",
                *components.RAW_NUMERIC,
                *components.RAW_CATEGORICAL,
                *components.ID_CATEGORICAL,
            ]
        )
    )
    validation = pd.read_csv(
        TRAIN_PATH,
        usecols=needed,
        encoding="utf-8-sig",
        low_memory=False,
    )
    validation = validation.loc[validation["season"].eq(2024)].copy()
    validation[ID] = validation[ID].astype(str)
    validation = validation.merge(
        oof[[ID, "v85_w40_symmetric"]], on=ID, how="left", validate="one_to_one"
    )
    if validation["v85_w40_symmetric"].isna().any():
        raise RuntimeError("Missing V85 OOF predictions")

    print("Rebuild 2023 -> 2024 V95 R state", flush=True)
    v95_state, v95_diagnostics = build_v95_state(2023)
    r_mask = validation["game_type"].eq("R").to_numpy()
    r_signal = components.v95_transform(
        validation.loc[r_mask],
        v95_state,
        V95_CURRENT_STRENGTH,
        V95_CONTEXT_GATE,
    )
    print("Train 2023 -> 2024 V91 F specialist", flush=True)
    f_rows = load_f_rows()
    f_prediction_by_id, f_diagnostics = train_predict_f(f_rows)
    f_mask = validation["game_type"].eq("F").to_numpy()
    f_prediction = f_prediction_by_id.reindex(validation.loc[f_mask, ID]).to_numpy(np.float64)
    if not np.isfinite(f_prediction).all():
        raise RuntimeError("Missing F predictions")

    base = validation["v85_w40_symmetric"].to_numpy(np.float64)
    profiles = []
    grid_rows = []
    reference_r_scale = 0.45
    reference_f_weight = 0.60
    for r_scale in (
        0.0, 0.20, 0.30, 0.40, 0.45, 0.50, 0.60,
        0.70, 0.75, 0.80, 0.90, 1.00, 1.10, 1.20,
    ):
        for f_weight in (
            0.0, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80,
        ):
            prediction = base.copy()
            prediction[r_mask] = components.apply_v95(base[r_mask], r_signal, r_scale)
            prediction[f_mask] = np.clip(
                (1.0 - f_weight) * base[f_mask] + f_weight * f_prediction,
                0.01,
                0.99,
            )
            scores = {
                item["segment"]: item["score"]
                for item in evaluate_profile(validation, prediction, "grid")
            }
            grid_rows.append(
                {
                    "r_scale": r_scale,
                    "f_weight": f_weight,
                    **scores,
                    "robust": scores["full"]
                    + min(scores["mar_jun"], scores["jul_aug"], scores["sep_plus"]),
                }
            )

    named = {
        "base": (0.0, 0.0),
        "r_only": (reference_r_scale, 0.0),
        "f_only": (0.0, reference_f_weight),
        "r_plus_f_v111": (reference_r_scale, reference_f_weight),
    }
    for label, (r_scale, f_weight) in named.items():
        prediction = base.copy()
        prediction[r_mask] = components.apply_v95(base[r_mask], r_signal, r_scale)
        prediction[f_mask] = np.clip(
            (1.0 - f_weight) * base[f_mask] + f_weight * f_prediction,
            0.01,
            0.99,
        )
        profiles.extend(evaluate_profile(validation, prediction, label))

    profile_frame = pd.DataFrame(profiles)
    grid = pd.DataFrame(grid_rows)
    component_frame = validation[[ID, TARGET, "game_type", "game_month"]].copy()
    component_frame["base"] = base
    component_frame["r_signal"] = 0.0
    component_frame.loc[r_mask, "r_signal"] = r_signal
    component_frame["f_expert"] = np.nan
    component_frame.loc[f_mask, "f_expert"] = f_prediction
    profile_frame.to_csv(ROOT / "v112_ablation_profiles.csv", index=False)
    grid.to_csv(ROOT / "v112_weight_grid.csv", index=False)
    component_frame.to_csv(ROOT / "v112_component_oof.csv", index=False)
    diagnostics = {
        "v95": v95_diagnostics,
        "f": f_diagnostics,
        "r_signal_active_share": float(np.mean(r_signal != 0.0)),
        "r_signal_mean": float(np.mean(r_signal)),
        "r_signal_abs_mean": float(np.mean(np.abs(r_signal))),
        "r_signal_max_abs": float(np.max(np.abs(r_signal))),
        "best_full": grid.nlargest(1, "full").iloc[0].to_dict(),
        "best_robust": grid.nlargest(1, "robust").iloc[0].to_dict(),
    }
    (ROOT / "v112_ablation_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    print("\nABLATION")
    print(profile_frame.pivot(index="profile", columns="segment", values="score").to_string())
    print("\nTOP FULL")
    print(grid.nlargest(12, "full").to_string(index=False))
    print("\nTOP ROBUST")
    print(grid.nlargest(12, "robust").to_string(index=False))
    print("\nDIAGNOSTICS")
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
