"""Reproduce the V85 directional candidates on the canonical 2024 replay.

This is an audit utility, not part of submitted inference.  V80's 2025 alpha
and both recent-form rules were frozen before this replay.  The 0.40 expert
weight is explicitly a bounded higher-upside probe and should not be mistaken
for an untouched holdout selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


CAUSE_ALPHA = 0.65
SYMMETRIC_ALPHA = -0.27466459492740136
POSITIVE_ALPHA = -0.5711663132213338
NEGATIVE_ALPHA = -0.2032007037853883


def score(y: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    prediction = np.clip(np.asarray(prediction, np.float64), 1e-5, 1 - 1e-5)
    y = np.asarray(y, np.float64)
    rate = float(y.mean())
    brier = float(np.mean((prediction - y) ** 2))
    return {
        "rows": int(len(y)),
        "brier": brier,
        "bss": float(100000 * (1 - brier / (rate * (1 - rate)))),
        "prediction_mean": float(prediction.mean()),
        "target_mean": rate,
    }


def phase_metrics(frame: pd.DataFrame, column: str) -> dict[str, dict]:
    month = frame.game_month.to_numpy(np.int16)
    masks = {
        "full": np.ones(len(frame), bool),
        "mar_jun": month <= 6,
        "jul_aug": (month >= 7) & (month <= 8),
        "sep_plus": month > 8,
    }
    y = frame.target.to_numpy(np.float64)
    prediction = frame[column].to_numpy(np.float64)
    return {name: score(y[mask], prediction[mask]) for name, mask in masks.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v80-predictions", type=Path, required=True)
    parser.add_argument("--recent-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    base = pd.read_csv(args.v80_predictions)
    recent = pd.read_csv(
        args.recent_predictions,
        usecols=[
            "row_id", "v14_season_pitcher_n",
            "v32_recent200_control_delta", "v84_signal",
        ],
    )
    frame = base.merge(recent, on="row_id", how="left", validate="one_to_one")
    if frame.v84_signal.isna().any():
        raise RuntimeError("Recent-form replay did not align one-to-one")

    direct = np.clip(frame.v41_expert.to_numpy(np.float64), 0.02, 0.98)
    direct_logit = np.log(direct) - np.log1p(-direct)
    cause_delta = frame.v80_cause_delta.to_numpy(np.float64)
    expert_logit = np.clip(direct_logit + CAUSE_ALPHA * cause_delta, -20, 20)
    frame["v85_expert_alpha65"] = 1 / (1 + np.exp(-expert_logit))

    symmetric = SYMMETRIC_ALPHA * frame.v84_signal.to_numpy(np.float64)
    raw = np.clip(
        frame.v32_recent200_control_delta.to_numpy(np.float64), -0.12, 0.12
    )
    eligible = frame.v14_season_pitcher_n.to_numpy(np.float64) >= 1200
    positive = np.where(eligible & (raw >= 0.003), raw, 0.0)
    negative = np.where(eligible & (raw <= -0.003), raw, 0.0)
    deadzone = POSITIVE_ALPHA * positive + NEGATIVE_ALPHA * negative

    exact = frame.v41_exact_fixed_25.to_numpy(np.float64)
    raw_base = frame.v30_exact_base.to_numpy(np.float64)
    metrics = {
        "version": "v85_directional_audit_1",
        "warning": (
            "2024 has been inspected repeatedly in this project; these are "
            "canonical replay diagnostics, not a fresh independent holdout."
        ),
        "cause_alpha": CAUSE_ALPHA,
        "base": phase_metrics(frame, "v41_exact_fixed_25"),
        "candidates": {},
    }
    for weight in (0.25, 0.40):
        cause = raw_base + weight * (
            frame.v85_expert_alpha65.to_numpy(np.float64) - raw_base
        )
        for profile, correction in (
            ("symmetric", symmetric), ("deadzone", deadzone)
        ):
            column = f"v85_w{int(weight * 100):02d}_{profile}"
            frame[column] = np.clip(cause + correction, 1e-5, 1 - 1e-5)
            phases = phase_metrics(frame, column)
            base_phases = metrics["base"]
            metrics["candidates"][column] = {
                "expert_weight": weight,
                "recent_profile": profile,
                "max_abs_change_vs_exact_v41": float(
                    np.max(np.abs(frame[column].to_numpy(float) - exact))
                ),
                "phases": phases,
                "bss_gain_vs_exact_v41": {
                    key: float(phases[key]["bss"] - base_phases[key]["bss"])
                    for key in phases
                },
            }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics_v85.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    keep = [
        "row_id", "target", "game_month", "v41_exact_fixed_25",
        "v85_expert_alpha65",
        *metrics["candidates"].keys(),
    ]
    frame[keep].to_csv(
        args.output_dir / "v85_validation_predictions.csv", index=False
    )
    for name, item in metrics["candidates"].items():
        gains = item["bss_gain_vs_exact_v41"]
        print(
            f"{name}: BSS={item['phases']['full']['bss']:.2f} "
            f"gain={gains['full']:+.2f} late={gains['sep_plus']:+.2f}"
        )


if __name__ == "__main__":
    main()
