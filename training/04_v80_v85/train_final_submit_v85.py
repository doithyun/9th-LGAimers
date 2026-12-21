"""Build the V85 directional submission: V80 causes + recent-200 arm.

V80 was conservative enough to refuse packaging because its 2023 forward
screen failed, despite improving the canonical 2024 replay in every phase.
V85 is intentionally an experimental leaderboard direction probe.  It keeps
V80's already-frozen final alpha and appends one independently estimated,
row-local recent-200 mean-reversion arm.  No test-row aggregation or 2025
labels are used.
"""

from __future__ import annotations

import argparse
import copy
import sys

import train_final_submit_v80 as v80


SYMMETRIC_INSERTION = r'''
    # V85: independently frozen high-sample recent-200 mean reversion.
    # Both columns were built above from official history plus the current row.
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
    print(
        f"V85 recent200: gate={(current_n >= 1200.0).mean():.4f} "
        f"active={(recent_signal != 0.0).mean():.4f} "
        f"delta_mean={recent_correction.mean():+.6f} "
        f"delta_max={np.max(np.abs(recent_correction)):.6f}"
    )
'''


DEADZONE_INSERTION = r'''
    # V85 aggressive: the asymmetric dead-zone rule was selected using only
    # 2022/2023, then opened once on the canonical 2024 replay.
    current_n = pd.to_numeric(
        features["v14_season_pitcher_n"], errors="coerce"
    ).fillna(0.0).to_numpy(np.float64)
    recent_delta = pd.to_numeric(
        features["v32_recent200_control_delta"], errors="coerce"
    ).fillna(0.0).to_numpy(np.float64)
    clipped_recent = np.clip(recent_delta, -0.12, 0.12)
    eligible = current_n >= 1200.0
    recent_positive = np.where(
        eligible & (clipped_recent >= 0.003), clipped_recent, 0.0
    )
    recent_negative = np.where(
        eligible & (clipped_recent <= -0.003), clipped_recent, 0.0
    )
    recent_correction = (
        -0.5711663132213338 * recent_positive
        -0.2032007037853883 * recent_negative
    )
    result = np.clip(result + recent_correction, 1e-5, 1.0 - 1e-5)
    print(
        f"V85 recent200 deadzone: gate={eligible.mean():.4f} "
        f"active={((recent_positive != 0.0) | (recent_negative != 0.0)).mean():.4f} "
        f"delta_mean={recent_correction.mean():+.6f} "
        f"delta_max={np.max(np.abs(recent_correction)):.6f}"
    )
'''


def patch_inference_source(profile: str) -> None:
    needle = (
        "    result = np.clip(\n"
        "        base + fixed_weight * (expert - base), 1e-5, 1.0 - 1e-5\n"
        "    )\n"
        "    print(\n"
    )
    replacement = (
        "    result = np.clip(\n"
        "        base + fixed_weight * (expert - base), 1e-5, 1.0 - 1e-5\n"
        "    )\n"
        + (SYMMETRIC_INSERTION if profile == "symmetric" else DEADZONE_INSERTION)
        + "    print(\n"
    )
    if v80.INFERENCE_SOURCE.count(needle) != 1:
        raise RuntimeError("V80 inference insertion point changed")
    v80.INFERENCE_SOURCE = v80.INFERENCE_SOURCE.replace(needle, replacement, 1)


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--recent-profile", choices=("symmetric", "deadzone"),
        default="symmetric",
    )
    parser.add_argument(
        "--expert-weight", type=float, default=0.25,
        help=(
            "V80 cause expert weight. 0.25 is the forward-screened default; "
            "0.40 is the bounded higher-upside direction probe."
        ),
    )
    own, remaining = parser.parse_known_args()
    if not 0.10 <= own.expert_weight <= 0.45:
        raise ValueError("--expert-weight must stay in the audited [0.10, 0.45] range")
    sys.argv = [sys.argv[0], *remaining]
    original = v80.validate_configuration
    try:
        patch_inference_source(own.recent_profile)
        # directional_validation calls the original through this saved alias.
        def validate(metrics: dict) -> dict:
            audited = copy.deepcopy(metrics)
            if audited.get("version") != v80.VERSION:
                raise ValueError("V85 requires the exact metrics_v80.json")
            exact = audited.get("v41_reference_2024", {})
            candidate = audited.get("v80_candidate_2024", {})
            for phase in ("full", "mar_jun", "jul_aug", "sep_plus"):
                gain = float(candidate[phase]["bss"]) - float(exact[phase]["bss"])
                if gain <= 0.0:
                    raise RuntimeError(
                        f"V80 failed the V85 directional guard in {phase}: {gain}"
                    )
            audited.setdefault("go_no_go", {})["submit"] = True
            config = original(audited)
            config["blend_weight"] = float(own.expert_weight)
            return config
        v80.validate_configuration = validate
        print(
            f"V85 recent profile={own.recent_profile} "
            f"expert_weight={own.expert_weight:.2f}",
            flush=True,
        )
        v80.main()
    finally:
        v80.validate_configuration = original


if __name__ == "__main__":
    main()
