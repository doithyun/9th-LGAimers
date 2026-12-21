"""Leakage-safe multivariate Trackman mechanics features for V79.

The fitted state is immutable for a target season: only aligned pitches with
``season < target_year`` are read.  At inference time every row is transformed
independently from its pitcher id and the already leakage-safe V33 fine-pitch
mix.  All covariance inverses, eigenvalues, Mahalanobis summaries, and pair
distances are precomputed while building the state.

Unlike V27/V30/V32/V33, this module models the *joint* release cloud and its
coupling with movement.  It never attempts to infer the mechanics of the
current pitch, which are unavailable in test.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


PITCH_TYPES = (
    "fourseam", "sinker", "cutter", "slider",
    "curve", "changeup", "splitter", "other",
)
TYPE_TO_BROAD = np.asarray([0, 0, 0, 1, 1, 2, 2, 3], np.int16)
BROAD_TYPES = ("fastball", "breaking", "offspeed", "other")

TYPE_METRICS = (
    "expected_log_n",
    "expected_reliability",
    "cloud_log_volume",
    "cloud_trace",
    "cloud_anisotropy",
    "cloud_abs_corr",
    "mahal_q90",
    "mahal_outlier_rate",
    "failure_centroid_gap",
    "coupling_canonical",
    "coupling_frobenius",
    "coupling_extension_speed_loss",
    "coupling_slot_movement_angle",
    "coupling_side_hbreak",
    "coupling_height_ivb",
)

PAIR_NAMES = ("fb_break", "fb_offspeed")
PAIR_METRICS = (
    "release_distance",
    "movement_distance",
    "release_movement_ratio",
    "reliability",
)

V79_FEATURE_COLUMNS = (
    "v79_tm_available",
    *(f"v79_{name}" for name in TYPE_METRICS),
    *(
        f"v79_{pair}_{metric}"
        for pair in PAIR_NAMES
        for metric in PAIR_METRICS
    ),
)

_CHI2_3_99 = 11.344866730144373
_RELEASE_STRENGTH = 120.0
_COUPLING_STRENGTH = 150.0
_PAIR_STRENGTH = 80.0
_EPS = 1e-7


def _normalise_id(value: object) -> str:
    if pd.isna(value):
        return "__MISSING__"
    text = str(value).strip()
    if text.endswith(".0"):
        head = text[:-2]
        if head.lstrip("-").isdigit():
            return head
    return text


def _weighted_mean_cov(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, np.float64)
    weights = np.asarray(weights, np.float64)
    total = float(weights.sum())
    if len(values) == 0 or total <= _EPS:
        dimension = values.shape[1]
        return np.zeros(dimension, np.float64), np.eye(dimension, dtype=np.float64)
    mean = np.sum(values * weights[:, None], axis=0) / total
    centred = values - mean
    covariance = (centred * weights[:, None]).T @ centred / total
    covariance = (covariance + covariance.T) * 0.5
    return mean, covariance


def _weighted_cross_cov(
    left: np.ndarray, right: np.ndarray, weights: np.ndarray,
) -> np.ndarray:
    total = float(np.asarray(weights, np.float64).sum())
    if len(left) == 0 or total <= _EPS:
        return np.zeros((left.shape[1], right.shape[1]), np.float64)
    left_mean = np.sum(left * weights[:, None], axis=0) / total
    right_mean = np.sum(right * weights[:, None], axis=0) / total
    return ((left - left_mean) * weights[:, None]).T @ (right - right_mean) / total


def _regularise_covariance(covariance: np.ndarray, diagonal_fraction: float = 0.03) -> np.ndarray:
    covariance = np.asarray(covariance, np.float64)
    diagonal = np.maximum(np.diag(covariance), 1e-4)
    output = (1.0 - diagonal_fraction) * covariance
    output += diagonal_fraction * np.diag(diagonal)
    output += 1e-4 * np.eye(len(covariance), dtype=np.float64)
    return (output + output.T) * 0.5


def _inverse_sqrt(covariance: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(_regularise_covariance(covariance))
    eigenvalues = np.maximum(eigenvalues, 1e-5)
    return (eigenvectors * (1.0 / np.sqrt(eigenvalues))) @ eigenvectors.T


def _safe_inverse(covariance: np.ndarray) -> np.ndarray:
    return np.linalg.pinv(_regularise_covariance(covariance), rcond=1e-7)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    values = np.asarray(values, np.float64)
    weights = np.asarray(weights, np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return 0.0
    order = np.argsort(values[valid], kind="stable")
    sorted_values = values[valid][order]
    sorted_weights = weights[valid][order]
    threshold = quantile * sorted_weights.sum()
    position = min(np.searchsorted(np.cumsum(sorted_weights), threshold, side="left"), len(order) - 1)
    return float(sorted_values[position])


def _weighted_corr(left: np.ndarray, right: np.ndarray, weights: np.ndarray) -> float:
    left = np.asarray(left, np.float64)
    right = np.asarray(right, np.float64)
    weights = np.asarray(weights, np.float64)
    valid = np.isfinite(left) & np.isfinite(right) & np.isfinite(weights) & (weights > 0)
    if valid.sum() < 3:
        return 0.0
    x, y, w = left[valid], right[valid], weights[valid]
    total = w.sum()
    x = x - np.sum(w * x) / total
    y = y - np.sum(w * y) / total
    denominator = np.sqrt(np.sum(w * x * x) * np.sum(w * y * y))
    if denominator <= _EPS:
        return 0.0
    return float(np.clip(np.sum(w * x * y) / denominator, -1.0, 1.0))


def _standardise_by_type(
    values: np.ndarray, types: np.ndarray, weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    output = np.zeros_like(values, dtype=np.float64)
    means = np.zeros((len(PITCH_TYPES), values.shape[1]), np.float64)
    scales = np.ones_like(means)
    for pitch_type in range(len(PITCH_TYPES)):
        mask = types == pitch_type
        mean, covariance = _weighted_mean_cov(values[mask], weights[mask])
        scale = np.sqrt(np.maximum(np.diag(covariance), 1e-5))
        means[pitch_type], scales[pitch_type] = mean, scale
        output[mask] = np.clip((values[mask] - mean) / scale, -8.0, 8.0)
    return output, means, scales


def _cloud_metrics(
    release: np.ndarray,
    weights: np.ndarray,
    target: np.ndarray,
    covariance: np.ndarray,
    fallback_q90: float,
    fallback_outlier: float,
    fallback_failure_gap: float,
    reliability: float,
) -> tuple[float, ...]:
    covariance = _regularise_covariance(covariance)
    inverse = _safe_inverse(covariance)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 1e-5)
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0 or not np.isfinite(logdet):
        logdet = float(np.log(eigenvalues).sum())
    diagonal = np.sqrt(np.maximum(np.diag(covariance), 1e-6))
    correlation = covariance / np.maximum(diagonal[:, None] * diagonal[None, :], 1e-6)
    off_diagonal = correlation[np.triu_indices(3, 1)]

    mean, _ = _weighted_mean_cov(release, weights)
    centred = release - mean
    mahal = np.einsum("ni,ij,nj->n", centred, inverse, centred, optimize=True)
    local_q90 = _weighted_quantile(mahal, weights, 0.90)
    local_outlier = float(np.sum(weights * (mahal > _CHI2_3_99)) / max(weights.sum(), _EPS))
    q90 = reliability * local_q90 + (1.0 - reliability) * fallback_q90
    outlier = reliability * local_outlier + (1.0 - reliability) * fallback_outlier

    success = target >= 0.5
    failure = ~success
    success_weight, failure_weight = weights[success].sum(), weights[failure].sum()
    if success_weight > _EPS and failure_weight > _EPS:
        success_mean, _ = _weighted_mean_cov(release[success], weights[success])
        failure_mean, _ = _weighted_mean_cov(release[failure], weights[failure])
        difference = failure_mean - success_mean
        local_gap = float(np.sqrt(max(difference @ inverse @ difference, 0.0)))
        event_n = min(success_weight, failure_weight)
        event_reliability = float(event_n / (event_n + 40.0))
    else:
        local_gap, event_reliability = fallback_failure_gap, 0.0
    failure_gap = event_reliability * local_gap + (1.0 - event_reliability) * fallback_failure_gap
    return (
        0.5 * float(logdet),
        float(np.trace(covariance) / 3.0),
        float(np.clip(eigenvalues[-1] / eigenvalues[0], 1.0, 100.0)),
        float(np.mean(np.abs(off_diagonal))),
        float(np.clip(q90, 0.0, 50.0)),
        float(np.clip(outlier, 0.0, 1.0)),
        float(np.clip(failure_gap, 0.0, 10.0)),
    )


def _coupling_metrics(
    release_covariance: np.ndarray,
    movement_covariance: np.ndarray,
    cross_covariance: np.ndarray,
    slot_movement_corr: float,
) -> tuple[float, ...]:
    release_covariance = _regularise_covariance(release_covariance)
    movement_covariance = _regularise_covariance(movement_covariance)
    whitened = (
        _inverse_sqrt(release_covariance)
        @ cross_covariance
        @ _inverse_sqrt(movement_covariance)
    )
    singular_values = np.clip(np.linalg.svd(whitened, compute_uv=False), 0.0, 1.0)
    scale = np.sqrt(
        np.maximum(np.diag(release_covariance)[:, None], 1e-6)
        * np.maximum(np.diag(movement_covariance)[None, :], 1e-6)
    )
    correlation = np.clip(cross_covariance / scale, -1.0, 1.0)
    return (
        float(singular_values[0]),
        float(np.sum(singular_values**2) / min(whitened.shape)),
        float(correlation[0, 0]),
        float(np.clip(slot_movement_corr, -1.0, 1.0)),
        float(correlation[2, 2]),
        float(correlation[1, 1]),
    )


def _geometry(
    first: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    second: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[float, float, float]:
    _, release_mean_a, release_cov_a, movement_mean_a, movement_cov_a = first
    _, release_mean_b, release_cov_b, movement_mean_b, movement_cov_b = second
    release_covariance = _regularise_covariance((release_cov_a + release_cov_b) * 0.5)
    movement_covariance = _regularise_covariance((movement_cov_a + movement_cov_b) * 0.5)
    release_difference = release_mean_a - release_mean_b
    movement_difference = movement_mean_a - movement_mean_b
    release_distance = float(np.sqrt(max(
        release_difference @ _safe_inverse(release_covariance) @ release_difference, 0.0,
    )))
    movement_distance = float(np.sqrt(max(
        movement_difference @ _safe_inverse(movement_covariance) @ movement_difference, 0.0,
    )))
    ratio = movement_distance / (release_distance + 0.5)
    return min(release_distance, 20.0), min(movement_distance, 20.0), min(ratio, 20.0)


def build_v79_state(aligned: pd.DataFrame, target_year: int) -> dict[str, np.ndarray]:
    """Fit V79 mechanics state using only completed seasons before ``target_year``."""
    required = {
        "season", "pitcher_id", "pitch_family", "control_success",
        "extension", "rel_height", "arm_rel_side", "rel_speed", "zone_speed",
        "induced_vert_break", "arm_horz_break", "spin_rate",
    }
    missing = sorted(required.difference(aligned.columns))
    if missing:
        raise ValueError(f"V79 aligned data missing columns: {missing}")

    source = aligned.loc[pd.to_numeric(aligned.season, errors="coerce").lt(target_year)].copy()
    if source.empty:
        raise ValueError(f"No V79 history before target year {target_year}")
    if pd.to_numeric(source.season, errors="coerce").ge(target_year).any():
        raise RuntimeError("V79 target-season leakage detected")

    source["pitcher_id"] = source.pitcher_id.map(_normalise_id)
    source["pitch_family"] = source.pitch_family.where(
        source.pitch_family.isin(PITCH_TYPES), "other"
    )
    type_lookup = {name: index for index, name in enumerate(PITCH_TYPES)}
    source["_type"] = source.pitch_family.map(type_lookup).astype(np.int16)
    source["_broad"] = TYPE_TO_BROAD[source._type.to_numpy(np.int16)]

    numeric_columns = (
        "extension", "rel_height", "arm_rel_side", "rel_speed", "zone_speed",
        "induced_vert_break", "arm_horz_break", "spin_rate", "control_success",
    )
    for column in numeric_columns:
        source[column] = pd.to_numeric(source[column], errors="coerce")
    valid = source[list(numeric_columns)].notna().all(axis=1)
    source = source.loc[valid].reset_index(drop=True)
    if source.empty:
        raise ValueError("No complete V79 mechanics rows")

    seasons = source.season.to_numpy(np.int16)
    gap = target_year - 1 - seasons
    weights = np.maximum(0.06, np.power(0.58, np.maximum(gap, 0))).astype(np.float64)
    target = source.control_success.to_numpy(np.float64)
    types = source._type.to_numpy(np.int16)
    broad = source._broad.to_numpy(np.int16)

    release_raw = source[["extension", "rel_height", "arm_rel_side"]].to_numpy(np.float64)
    speed_loss = source.rel_speed.to_numpy(np.float64) - source.zone_speed.to_numpy(np.float64)
    induced = source.induced_vert_break.to_numpy(np.float64)
    horizontal = source.arm_horz_break.to_numpy(np.float64)
    movement_raw = np.column_stack([
        speed_loss,
        induced,
        horizontal,
        np.log1p(np.maximum(source.spin_rate.to_numpy(np.float64), 0.0)),
        np.hypot(induced, horizontal),
    ])
    slot_angle = np.arctan2(release_raw[:, 2], release_raw[:, 1])
    movement_angle = np.arctan2(horizontal, induced)

    release_z, release_type_mean, release_type_scale = _standardise_by_type(
        release_raw, types, weights
    )
    movement_z, movement_type_mean, movement_type_scale = _standardise_by_type(
        movement_raw, types, weights
    )
    universal_release_mean, universal_release_cov = _weighted_mean_cov(release_raw, weights)
    universal_movement_mean, universal_movement_cov = _weighted_mean_cov(movement_raw, weights)
    universal_release_scale = np.sqrt(np.maximum(np.diag(universal_release_cov), 1e-5))
    universal_movement_scale = np.sqrt(np.maximum(np.diag(universal_movement_cov), 1e-5))
    release_pair = np.clip(
        (release_raw - universal_release_mean) / universal_release_scale, -8.0, 8.0
    )
    movement_pair = np.clip(
        (movement_raw - universal_movement_mean) / universal_movement_scale, -8.0, 8.0
    )

    global_release_cov = np.zeros((len(PITCH_TYPES), 3, 3), np.float64)
    global_movement_cov = np.zeros((len(PITCH_TYPES), 5, 5), np.float64)
    global_cross_cov = np.zeros((len(PITCH_TYPES), 3, 5), np.float64)
    global_slot_corr = np.zeros(len(PITCH_TYPES), np.float64)
    global_profile = np.zeros((len(PITCH_TYPES), len(TYPE_METRICS) - 2), np.float64)
    global_mix = np.zeros(len(PITCH_TYPES), np.float64)

    for pitch_type in range(len(PITCH_TYPES)):
        mask = types == pitch_type
        local_weight = weights[mask]
        global_mix[pitch_type] = local_weight.sum()
        _, release_covariance = _weighted_mean_cov(release_z[mask], local_weight)
        _, movement_covariance = _weighted_mean_cov(movement_z[mask], local_weight)
        release_covariance = _regularise_covariance(release_covariance)
        movement_covariance = _regularise_covariance(movement_covariance)
        cross_covariance = _weighted_cross_cov(release_z[mask], movement_z[mask], local_weight)
        global_release_cov[pitch_type] = release_covariance
        global_movement_cov[pitch_type] = movement_covariance
        global_cross_cov[pitch_type] = cross_covariance
        global_slot_corr[pitch_type] = _weighted_corr(
            slot_angle[mask], movement_angle[mask], local_weight
        )
        baseline_cloud = _cloud_metrics(
            release_z[mask], local_weight, target[mask], release_covariance,
            0.0, 0.0, 0.0, 1.0,
        )
        baseline_coupling = _coupling_metrics(
            release_covariance, movement_covariance, cross_covariance,
            global_slot_corr[pitch_type],
        )
        global_profile[pitch_type] = (*baseline_cloud, *baseline_coupling)
    global_mix = (global_mix + 2.0) / (global_mix.sum() + 2.0 * len(PITCH_TYPES))

    pitcher_ids = np.asarray(sorted(source.pitcher_id.unique()), dtype=np.str_)
    pitcher_lookup = {pitcher_id: index for index, pitcher_id in enumerate(pitcher_ids)}
    pindex = source.pitcher_id.map(pitcher_lookup).to_numpy(np.int32)
    n_pitchers, n_types = len(pitcher_ids), len(PITCH_TYPES)

    type_metrics = np.zeros((n_pitchers, n_types, len(TYPE_METRICS)), np.float64)
    type_metrics[:, :, 2:] = global_profile[None, :, :]
    type_count = np.zeros((n_pitchers, n_types), np.float64)

    # Universal-coordinate fine and broad clouds are temporary build-time data
    # used to precompute pair separation.  They are not shipped to inference.
    fine_geometry: list[list[tuple | None]] = [
        [None for _ in range(n_types)] for _ in range(n_pitchers)
    ]
    broad_geometry: list[list[tuple | None]] = [
        [None for _ in range(len(BROAD_TYPES))] for _ in range(n_pitchers)
    ]

    global_fine_geometry: list[tuple] = []
    for pitch_type in range(n_types):
        mask = types == pitch_type
        release_mean, release_cov = _weighted_mean_cov(release_pair[mask], weights[mask])
        movement_mean, movement_cov = _weighted_mean_cov(movement_pair[mask], weights[mask])
        global_fine_geometry.append((
            float(weights[mask].sum()), release_mean, _regularise_covariance(release_cov),
            movement_mean, _regularise_covariance(movement_cov),
        ))

    global_broad_geometry: list[tuple] = []
    for family in range(len(BROAD_TYPES)):
        mask = broad == family
        release_mean, release_cov = _weighted_mean_cov(release_pair[mask], weights[mask])
        movement_mean, movement_cov = _weighted_mean_cov(movement_pair[mask], weights[mask])
        global_broad_geometry.append((
            float(weights[mask].sum()), release_mean, _regularise_covariance(release_cov),
            movement_mean, _regularise_covariance(movement_cov),
        ))

    grouped_indices = source.groupby(["pitcher_id", "_type"], sort=False, observed=True).indices
    for (pitcher_id, pitch_type), positions in grouped_indices.items():
        positions = np.asarray(positions, np.int64)
        pitcher = pitcher_lookup[pitcher_id]
        pitch_type = int(pitch_type)
        local_weight = weights[positions]
        count = float(local_weight.sum())
        reliability = count / (count + _RELEASE_STRENGTH)
        type_count[pitcher, pitch_type] = count

        _, release_covariance_local = _weighted_mean_cov(release_z[positions], local_weight)
        _, movement_covariance_local = _weighted_mean_cov(movement_z[positions], local_weight)
        release_covariance = _regularise_covariance(
            reliability * release_covariance_local
            + (1.0 - reliability) * global_release_cov[pitch_type]
        )
        movement_covariance = _regularise_covariance(
            reliability * movement_covariance_local
            + (1.0 - reliability) * global_movement_cov[pitch_type]
        )
        coupling_reliability = count / (count + _COUPLING_STRENGTH)
        cross_covariance_local = _weighted_cross_cov(
            release_z[positions], movement_z[positions], local_weight
        )
        cross_covariance = (
            coupling_reliability * cross_covariance_local
            + (1.0 - coupling_reliability) * global_cross_cov[pitch_type]
        )
        local_slot_corr = _weighted_corr(
            slot_angle[positions], movement_angle[positions], local_weight
        )
        slot_corr = (
            coupling_reliability * local_slot_corr
            + (1.0 - coupling_reliability) * global_slot_corr[pitch_type]
        )
        fallback = global_profile[pitch_type]
        cloud = _cloud_metrics(
            release_z[positions], local_weight, target[positions], release_covariance,
            float(fallback[4]), float(fallback[5]), float(fallback[6]), reliability,
        )
        coupling = _coupling_metrics(
            release_covariance, movement_covariance, cross_covariance, slot_corr
        )
        type_metrics[pitcher, pitch_type] = (
            np.log1p(count), reliability, *cloud, *coupling,
        )

        pair_reliability = count / (count + _PAIR_STRENGTH)
        release_mean_local, release_cov_local = _weighted_mean_cov(
            release_pair[positions], local_weight
        )
        movement_mean_local, movement_cov_local = _weighted_mean_cov(
            movement_pair[positions], local_weight
        )
        global_geometry = global_fine_geometry[pitch_type]
        fine_geometry[pitcher][pitch_type] = (
            count,
            pair_reliability * release_mean_local + (1.0 - pair_reliability) * global_geometry[1],
            _regularise_covariance(
                pair_reliability * release_cov_local + (1.0 - pair_reliability) * global_geometry[2]
            ),
            pair_reliability * movement_mean_local + (1.0 - pair_reliability) * global_geometry[3],
            _regularise_covariance(
                pair_reliability * movement_cov_local + (1.0 - pair_reliability) * global_geometry[4]
            ),
        )

    broad_indices = source.groupby(["pitcher_id", "_broad"], sort=False, observed=True).indices
    for (pitcher_id, family), positions in broad_indices.items():
        positions = np.asarray(positions, np.int64)
        pitcher, family = pitcher_lookup[pitcher_id], int(family)
        local_weight = weights[positions]
        count = float(local_weight.sum())
        reliability = count / (count + _RELEASE_STRENGTH)
        release_mean, release_cov = _weighted_mean_cov(release_pair[positions], local_weight)
        movement_mean, movement_cov = _weighted_mean_cov(movement_pair[positions], local_weight)
        fallback = global_broad_geometry[family]
        broad_geometry[pitcher][family] = (
            count,
            reliability * release_mean + (1.0 - reliability) * fallback[1],
            _regularise_covariance(reliability * release_cov + (1.0 - reliability) * fallback[2]),
            reliability * movement_mean + (1.0 - reliability) * fallback[3],
            _regularise_covariance(reliability * movement_cov + (1.0 - reliability) * fallback[4]),
        )

    pair_metrics = np.zeros((n_pitchers, len(PAIR_NAMES), len(PAIR_METRICS)), np.float64)
    pair_families = ((0, 1), (0, 2))
    family_members = {
        family: np.flatnonzero(TYPE_TO_BROAD == family) for family in range(len(BROAD_TYPES))
    }
    for pair_index, (first_family, second_family) in enumerate(pair_families):
        global_pair = _geometry(
            global_broad_geometry[first_family], global_broad_geometry[second_family]
        )
        for pitcher in range(n_pitchers):
            selected: list[tuple] = []
            selected_counts: list[float] = []
            for family in (first_family, second_family):
                members = family_members[family]
                best_type = int(members[np.argmax(type_count[pitcher, members])])
                best_count = float(type_count[pitcher, best_type])
                geometry = fine_geometry[pitcher][best_type]
                # Rare fine types (notably cutter) are replaced by the much
                # more stable pitcher-level broad-family cloud.
                if best_count < 40.0 or geometry is None:
                    geometry = broad_geometry[pitcher][family]
                if geometry is None:
                    geometry = global_broad_geometry[family]
                    best_count = 0.0
                else:
                    best_count = float(geometry[0])
                selected.append(geometry)
                selected_counts.append(best_count)
            local_pair = _geometry(selected[0], selected[1])
            reliability = float(np.sqrt(
                selected_counts[0] / (selected_counts[0] + _PAIR_STRENGTH)
                * selected_counts[1] / (selected_counts[1] + _PAIR_STRENGTH)
            ))
            blended = tuple(
                reliability * local + (1.0 - reliability) * fallback
                for local, fallback in zip(local_pair, global_pair)
            )
            pair_metrics[pitcher, pair_index] = (*blended, reliability)

    state = {
        "version": np.asarray([79], np.int16),
        "target_year": np.asarray([target_year], np.int16),
        "pitcher_ids": pitcher_ids,
        "pitch_types": np.asarray(PITCH_TYPES, dtype=np.str_),
        "global_mix": global_mix.astype(np.float32),
        "type_metrics": type_metrics.astype(np.float32),
        "pair_metrics": pair_metrics.astype(np.float32),
        # Kept for reproducibility/audit; transform performs no matrix work.
        "release_type_mean": release_type_mean.astype(np.float32),
        "release_type_scale": release_type_scale.astype(np.float32),
        "movement_type_mean": movement_type_mean.astype(np.float32),
        "movement_type_scale": movement_type_scale.astype(np.float32),
    }
    return state


def transform_v79(features: pd.DataFrame, state: dict[str, np.ndarray]) -> pd.DataFrame:
    """Add 24 row-local V79 features using V33 fine-pitch mixture columns."""
    if "pitcher_id" not in features:
        raise ValueError("V79 features require pitcher_id")
    missing_mix = [
        f"v33_mix_{pitch_type}"
        for pitch_type in PITCH_TYPES
        if f"v33_mix_{pitch_type}" not in features
    ]
    if missing_mix:
        raise ValueError(f"V79 requires V33 fine-pitch mix columns: {missing_mix}")

    pitcher_lookup = {
        str(pitcher_id): index for index, pitcher_id in enumerate(state["pitcher_ids"])
    }
    mapped = features.pitcher_id.map(_normalise_id).map(pitcher_lookup)
    matched = mapped.notna().to_numpy()
    safe_pitcher = mapped.fillna(0).to_numpy(np.int32)

    mix = np.column_stack([
        pd.to_numeric(features[f"v33_mix_{pitch_type}"], errors="coerce").to_numpy(float)
        for pitch_type in PITCH_TYPES
    ])
    mix = np.where(np.isfinite(mix), np.maximum(mix, 0.0), 0.0)
    total = mix.sum(axis=1)
    empty = total <= _EPS
    mix[~empty] /= total[~empty, None]
    mix[empty] = np.asarray(state["global_mix"], np.float64)

    selected_type_metrics = np.asarray(state["type_metrics"], np.float64)[safe_pitcher]
    expected = np.einsum("nt,ntk->nk", mix, selected_type_metrics, optimize=True)
    output: dict[str, np.ndarray] = {
        "v79_tm_available": matched.astype(np.float32),
    }
    for metric_index, metric in enumerate(TYPE_METRICS):
        values = expected[:, metric_index]
        output[f"v79_{metric}"] = np.where(matched, values, np.nan).astype(np.float32)

    selected_pair_metrics = np.asarray(state["pair_metrics"], np.float64)[safe_pitcher]
    for pair_index, pair in enumerate(PAIR_NAMES):
        for metric_index, metric in enumerate(PAIR_METRICS):
            values = selected_pair_metrics[:, pair_index, metric_index]
            output[f"v79_{pair}_{metric}"] = np.where(matched, values, np.nan).astype(np.float32)

    result = pd.DataFrame(output, index=features.index)
    if tuple(result.columns) != V79_FEATURE_COLUMNS:
        raise RuntimeError("V79 feature schema changed unexpectedly")
    return result

