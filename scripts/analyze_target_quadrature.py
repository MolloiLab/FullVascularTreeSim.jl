#!/usr/bin/env python3
"""Decompose final coverage into demand-sampling and terminal-placement effects.

This audit reconstructs the production ``sample_domain_points`` target set
from the exported target mask and run metadata, evaluates it against an
independent uniform volume sample, and compares intended demand points with
exported predicted terminal endpoints. It supports the deterministic
systematic rule and the physical BCC rule, including BCC density tuning and
exact-count completion. Distances are centerline distances in physical space;
vessel radii are intentionally not subtracted.
"""

from __future__ import annotations

import argparse
import array
import csv
import importlib.util
import json
import math
import os
import sys
from dataclasses import dataclass
from itertools import product

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT_PATH = os.path.join(REPO_ROOT, "scripts", "audit_final_geometry_coverage.py")
SPEC = importlib.util.spec_from_file_location("final_geometry_audit", AUDIT_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)
AUDIT.require_numeric_deps()

from scipy.spatial import cKDTree  # noqa: E402


@dataclass(frozen=True)
class TerminalLoad:
    endpoints_cm: np.ndarray
    segment_rows: int
    terminal_rows: int
    predicted_terminal_rows: int


@dataclass(frozen=True)
class TargetReconstruction:
    points_cm: np.ndarray
    method: str
    metadata: dict[str, object]


def radical_inverse(index: int, base: int) -> float:
    factor = 1.0 / base
    value = 0.0
    while index > 0:
        value += (index % base) * factor
        index //= base
        factor /= base
    return value


def deterministic_domain_points(
    mask,
    count: int,
    pair_offset: float = 1.0 / 6.0,
    pair_layout: str = "body_diagonal",
):
    """Reconstruct Julia's deterministic target quadrature exactly."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    if not 0.0 < pair_offset < 0.5:
        raise ValueError("pair_offset must lie strictly between 0 and 0.5")
    if pair_layout not in ("body_diagonal", "axis"):
        raise ValueError("pair_layout must be body_diagonal or axis")
    if count == 0:
        return np.empty((0, 3), dtype=np.float64)

    # Julia traverses i fastest, then j, then k (column-major linear order).
    foreground = np.flatnonzero(mask.mask.ravel(order="F"))
    voxel_count = int(foreground.size)
    if voxel_count == 0:
        raise ValueError("target mask has no foreground voxels")

    row0 = np.arange(count, dtype=np.float64)
    positions = np.floor((row0 + 0.5) * voxel_count / count).astype(np.int64)
    positions = np.minimum(positions, voxel_count - 1)
    chosen_linear = foreground[positions]

    starts = np.r_[0, np.flatnonzero(np.diff(positions)) + 1]
    ends = np.r_[starts[1:], count]
    multiplicities = ends - starts
    occurrence = np.arange(count, dtype=np.int64) - np.repeat(starts, multiplicities) + 1
    repeated_multiplicity = np.repeat(multiplicities, multiplicities)

    nx, ny, _ = mask.mask.shape
    indices = np.empty((count, 3), dtype=np.float64)
    indices[:, 0] = chosen_linear % nx
    indices[:, 1] = (chosen_linear // nx) % ny
    indices[:, 2] = chosen_linear // (nx * ny)
    jitter = np.zeros((count, 3), dtype=np.float64)

    pair_rows = repeated_multiplicity == 2
    if np.any(pair_rows):
        direction = np.where(occurrence[pair_rows] == 1, -1.0, 1.0)
        if pair_layout == "body_diagonal":
            diagonal = chosen_linear[pair_rows] % 4
            signs = np.ones((int(np.count_nonzero(pair_rows)), 3), dtype=np.float64)
            signs[diagonal == 1, 2] = -1.0
            signs[diagonal == 2, 1] = -1.0
            signs[diagonal == 3, 0] = -1.0
            jitter[pair_rows] = pair_offset * direction[:, None] * signs
        else:
            pair_indices = indices[pair_rows].astype(np.int64)
            # Cycling on i+j+k is invariant to coordinate permutation and
            # balances the three axial split orientations over a regular mask.
            axes = np.sum(pair_indices, axis=1) % 3
            pair_jitter = np.zeros((len(axes), 3), dtype=np.float64)
            pair_jitter[np.arange(len(axes)), axes] = pair_offset * direction
            jitter[pair_rows] = pair_jitter

    many_rows = repeated_multiplicity > 2
    for row in np.flatnonzero(many_rows):
        current = int(occurrence[row])
        jitter[row] = (
            radical_inverse(current, 2) - 0.5,
            radical_inverse(current, 3) - 0.5,
            radical_inverse(current, 5) - 0.5,
        )

    # NRRD origin is the center of index (0,0,0), whereas the Julia domain
    # origin is the lower voxel corner. Therefore offsets from the voxel center
    # map directly through the NRRD direction matrix.
    return mask.origin_cm[None, :] + (indices + jitter) @ mask.directions_cm.T


def load_predicted_terminal_endpoints(csv_path: str) -> TerminalLoad:
    """Load leaf endpoints classified by the flow-facing CSV label contract."""
    parents = array.array("q")
    predicted = bytearray()
    segment_rows = 0

    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"segment_id", "parent_segment_id", "label"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"arterial CSV is missing columns: {sorted(missing)}")
        for row in reader:
            segment_rows += 1
            segment_id = int(row["segment_id"])
            if segment_id != segment_rows:
                raise ValueError(
                    f"segment ids are not contiguous at row {segment_rows}: {segment_id}"
                )
            parent_id = int(row["parent_segment_id"])
            if parent_id < 0 or parent_id >= segment_id:
                raise ValueError(f"invalid parent {parent_id} for segment {segment_id}")
            parents.append(parent_id)
            predicted.append(row["label"].strip().lower() in ("grown", "subdivided"))

    parent_array = np.frombuffer(parents, dtype=np.int64)
    child_counts = np.bincount(parent_array, minlength=segment_rows + 1)
    leaf_mask = child_counts[1:] == 0
    predicted_mask = np.frombuffer(predicted, dtype=np.uint8) > 0
    predicted_leaf_mask = leaf_mask & predicted_mask
    expected = int(np.count_nonzero(predicted_leaf_mask))
    endpoints = np.empty((expected, 3), dtype=np.float64)

    used = 0
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row0, row in enumerate(reader):
            if not predicted_leaf_mask[row0]:
                continue
            endpoints[used] = (
                float(row["x2_cm"]),
                float(row["y2_cm"]),
                float(row["z2_cm"]),
            )
            used += 1
    if used != expected:
        raise RuntimeError(f"loaded {used} predicted endpoints, expected {expected}")
    return TerminalLoad(
        endpoints_cm=endpoints,
        segment_rows=segment_rows,
        terminal_rows=int(np.count_nonzero(leaf_mask)),
        predicted_terminal_rows=expected,
    )


def distance_summary(distances_cm, *, confidence: float = 0.99):
    distances_mm = np.asarray(distances_cm, dtype=np.float64) * 10.0
    count = int(distances_mm.size)
    if count == 0:
        raise ValueError("cannot summarize an empty distance vector")
    alpha = 1.0 - confidence
    epsilon = math.sqrt(math.log(2.0 / alpha) / (2.0 * count))
    lower_probability = max(0.0, 0.95 - epsilon)
    upper_probability = min(1.0, 0.95 + epsilon)
    return {
        "samples": count,
        "p50_mm": float(np.quantile(distances_mm, 0.50)),
        "p90_mm": float(np.quantile(distances_mm, 0.90)),
        "p95_mm": float(np.quantile(distances_mm, 0.95)),
        "p95_dkw_lower_mm": float(np.quantile(distances_mm, lower_probability)),
        "p95_dkw_upper_mm": float(np.quantile(distances_mm, upper_probability)),
        "p99_mm": float(np.quantile(distances_mm, 0.99)),
        "max_mm": float(np.max(distances_mm)),
        "dkw_confidence": confidence,
        "dkw_epsilon": epsilon,
    }


def nearest_distances(query_cm, reference_cm, *, workers: int):
    tree = cKDTree(np.asarray(reference_cm, dtype=np.float64))
    distances, _ = tree.query(np.asarray(query_cm, dtype=np.float64), k=1, workers=workers)
    return distances


def centered_cube_p95_mm(volume_cm3: float, count: int) -> float:
    """Exact p95 radius for equal-volume, center-sampled cubic cells."""
    lo = 0.5
    hi = 1.0 / math.sqrt(2.0)
    for _ in range(80):
        radius = 0.5 * (lo + hi)
        cap_height = radius - 0.5
        enclosed = (
            4.0 * math.pi * radius**3 / 3.0
            - 6.0
            * math.pi
            * cap_height**2
            * (radius - cap_height / 3.0)
        )
        if enclosed < 0.95:
            lo = radius
        else:
            hi = radius
    unit_cube_p95 = 0.5 * (lo + hi)
    return 10.0 * unit_cube_p95 * (volume_cm3 / count) ** (1.0 / 3.0)


def infinite_bcc_reference(
    volume_cm3: float,
    count: int,
    sample_count: int,
    seed: int,
    *,
    workers: int,
):
    """Monte Carlo p95 for an unbounded BCC lattice at the requested density."""
    spacing_cm = (2.0 * volume_cm3 / count) ** (1.0 / 3.0)
    coordinates = np.arange(-2, 4, dtype=np.float64)
    gx, gy, gz = np.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
    corners = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    body_centers = corners + 0.5
    sites_cm = spacing_cm * np.vstack((corners, body_centers))
    rng = np.random.default_rng(seed)
    query_cm = spacing_cm * rng.random((sample_count, 3), dtype=np.float64)
    distances = nearest_distances(query_cm, sites_cm, workers=workers)
    return {
        "lattice": "body_centered_cubic",
        "voronoi_cell": "truncated_octahedron",
        "cubic_cell_spacing_mm": 10.0 * spacing_cm,
        **distance_summary(distances),
    }


def bcc_points_in_mask(mask, spacing_cm: float, phase_fraction):
    """Generate one translated BCC lattice and retain sites in the mask."""
    directions = np.asarray(mask.directions_cm, dtype=np.float64)
    gram = directions.T @ directions
    voxel_sizes = np.sqrt(np.diag(gram))
    if not np.allclose(gram, np.diag(np.diag(gram)), rtol=0.0, atol=1e-12):
        raise ValueError("mask BCC benchmark requires orthogonal NRRD directions")
    if not np.allclose(voxel_sizes, voxel_sizes[0], rtol=1e-12, atol=1e-12):
        raise ValueError("mask BCC benchmark requires isotropic voxels")
    spacing_index = spacing_cm / voxel_sizes[0]

    foreground = np.argwhere(mask.mask)
    if len(foreground) == 0:
        raise ValueError("target mask has no foreground voxels")
    lower = np.min(foreground, axis=0).astype(np.float64) - 0.5
    upper = np.max(foreground, axis=0).astype(np.float64) + 0.5
    phase = spacing_index * np.asarray(phase_fraction, dtype=np.float64)
    chunks = []
    for body_offset in (0.0, 0.5):
        base = phase + body_offset * spacing_index
        lattice_axes = []
        for dimension in range(3):
            first = math.ceil((lower[dimension] - base[dimension]) / spacing_index)
            last = math.floor((upper[dimension] - base[dimension]) / spacing_index)
            lattice_axes.append(
                base[dimension]
                + spacing_index * np.arange(first, last + 1, dtype=np.float64)
            )
        gx, gy, gz = np.meshgrid(*lattice_axes, indexing="ij")
        points_index = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
        voxels = np.floor(points_index + 0.5).astype(np.int64)
        in_bounds = np.all(voxels >= 0, axis=1)
        in_bounds &= np.all(voxels < np.asarray(mask.mask.shape), axis=1)
        points_index = points_index[in_bounds]
        voxels = voxels[in_bounds]
        inside = mask.mask[voxels[:, 0], voxels[:, 1], voxels[:, 2]]
        chunks.append(points_index[inside])
    points_index = np.vstack(chunks)
    return mask.origin_cm[None, :] + points_index @ directions.T


def complete_bcc_count(mask, points_cm, target_count: int, *, workers: int):
    """Fill a small BCC boundary deficit at farthest foreground voxel centers."""
    deficit = target_count - len(points_cm)
    if deficit < 0:
        raise ValueError("BCC completion requires a base lattice at or below target count")
    if deficit == 0:
        return points_cm, {
            "supplement_count": 0,
            "supplement_candidate_min_distance_mm": 0.0,
            "supplement_candidate_max_distance_mm": 0.0,
        }
    # Match Julia's column-major foreground traversal and deterministic tie
    # ordering. This matters only at the exact cutoff between equally distant
    # boundary candidates, but it keeps this independent reconstruction exact.
    foreground_linear = np.flatnonzero(mask.mask.ravel(order="F"))
    if deficit > len(foreground_linear):
        raise ValueError(
            "BCC deficit "
            f"{deficit} exceeds foreground-center candidates {len(foreground_linear)}"
        )
    nx, ny, _ = mask.mask.shape
    foreground = np.empty((len(foreground_linear), 3), dtype=np.float64)
    foreground[:, 0] = foreground_linear % nx
    foreground[:, 1] = (foreground_linear // nx) % ny
    foreground[:, 2] = foreground_linear // (nx * ny)
    centers_cm = mask.origin_cm[None, :] + foreground @ mask.directions_cm.T
    distances = nearest_distances(centers_cm, points_cm, workers=workers)
    ranked = np.lexsort((foreground_linear, -distances))
    selected = np.sort(ranked[:deficit])
    completed = np.vstack((points_cm, centers_cm[selected]))
    return completed, {
        "supplement_count": deficit,
        "supplement_candidate_min_distance_mm": 10.0
        * float(np.min(distances[selected])),
        "supplement_candidate_max_distance_mm": 10.0
        * float(np.max(distances[selected])),
    }


def reconstruct_bcc_domain_points(mask, target_count: int, *, workers: int):
    """Reproduce Julia's physical BCC target sampler and completion rule."""
    if target_count <= 0:
        raise ValueError("target count must be positive")
    voxel_volume_cm3 = abs(float(np.linalg.det(mask.directions_cm)))
    volume_cm3 = int(np.count_nonzero(mask.mask)) * voxel_volume_cm3
    ideal_spacing_cm = (2.0 * volume_cm3 / target_count) ** (1.0 / 3.0)
    spacing_cm = ideal_spacing_cm
    best_spacing_cm = math.nan
    best_points = None
    best_count = -1

    # This is deliberately the same finite iteration used by Julia rather
    # than a generic root solver: target reconstruction must match production.
    for _ in range(8):
        candidate = bcc_points_in_mask(mask, spacing_cm, (0.0, 0.0, 0.0))
        candidate_count = len(candidate)
        if candidate_count <= target_count and candidate_count > best_count:
            best_count = candidate_count
            best_spacing_cm = spacing_cm
            best_points = candidate
        if candidate_count == target_count:
            break
        if candidate_count == 0:
            spacing_cm *= 0.8
        else:
            next_spacing = spacing_cm * (candidate_count / target_count) ** (1.0 / 3.0)
            if next_spacing == spacing_cm:
                spacing_cm *= 1.001 if candidate_count > target_count else 0.999
            else:
                spacing_cm = next_spacing

    if best_points is None:
        spacing_cm = max(spacing_cm, ideal_spacing_cm)
        for _ in range(100):
            spacing_cm *= 1.001
            candidate = bcc_points_in_mask(mask, spacing_cm, (0.0, 0.0, 0.0))
            if len(candidate) <= target_count:
                best_count = len(candidate)
                best_spacing_cm = spacing_cm
                best_points = candidate
                break
    if best_points is None:
        raise RuntimeError(f"could not tune a BCC lattice at or below {target_count} sites")
    if best_count == 0:
        raise ValueError("BCC reconstruction reached zero base sites")

    completed, completion = complete_bcc_count(
        mask, best_points, target_count, workers=workers
    )
    return TargetReconstruction(
        points_cm=completed,
        method="bcc",
        metadata={
            "lattice": "body_centered_cubic",
            "voronoi_cell": "truncated_octahedron",
            "anchor": "first_target_mask_voxel_center",
            "base_site_count": best_count,
            "cubic_cell_spacing_mm": 10.0 * best_spacing_cm,
            "ideal_cubic_cell_spacing_mm": 10.0 * ideal_spacing_cm,
            **completion,
        },
    )


def anatomical_bcc_references(
    mask,
    volume_cm3: float,
    target_count: int,
    audit_points,
    *,
    phase_divisions: int,
    workers: int,
):
    """Evaluate translated BCC lattices clipped to the actual mask."""
    ideal_spacing_cm = (2.0 * volume_cm3 / target_count) ** (1.0 / 3.0)
    phase_values = np.arange(phase_divisions, dtype=np.float64) / phase_divisions
    candidates = []
    for phase in product(phase_values, repeat=3):
        spacing_cm = ideal_spacing_cm
        best = None
        best_below = None
        seen = set()
        for _ in range(8):
            points = bcc_points_in_mask(mask, spacing_cm, phase)
            count = len(points)
            key = (count, round(spacing_cm, 15))
            if key in seen:
                break
            seen.add(key)
            error = abs(count - target_count)
            if best is None or error < best[0]:
                best = (error, spacing_cm, points)
            if count <= target_count:
                deficit = target_count - count
                if best_below is None or deficit < best_below[0]:
                    best_below = (deficit, spacing_cm, points)
            spacing_cm *= (count / target_count) ** (1.0 / 3.0)
        assert best is not None
        if best_below is None:
            fallback_spacing = best[1]
            for _ in range(20):
                fallback_spacing *= 1.001
                fallback_points = bcc_points_in_mask(mask, fallback_spacing, phase)
                if len(fallback_points) <= target_count:
                    best_below = (
                        target_count - len(fallback_points),
                        fallback_spacing,
                        fallback_points,
                    )
                    break
        if best_below is None:
            raise RuntimeError(f"could not obtain a BCC count below target for phase {phase}")
        _, spacing_cm, points = best
        distances = nearest_distances(audit_points, points, workers=workers)
        summary = distance_summary(distances)
        count = len(points)
        density_normalization = (count / target_count) ** (1.0 / 3.0)
        exact_points, completion = complete_bcc_count(
            mask, best_below[2], target_count, workers=workers
        )
        exact_summary = distance_summary(
            nearest_distances(audit_points, exact_points, workers=workers)
        )
        candidates.append(
            {
                "phase_fraction": [float(value) for value in phase],
                "site_count": count,
                "target_count_error": count - target_count,
                "cubic_cell_spacing_mm": 10.0 * spacing_cm,
                "density_normalized_p95_mm": summary["p95_mm"]
                * density_normalization,
                "density_normalized_p99_mm": summary["p99_mm"]
                * density_normalization,
                "exact_count_spacing_mm": 10.0 * best_below[1],
                "exact_count_completion": completion,
                "exact_count_coverage": exact_summary,
                **summary,
            }
        )
    return sorted(
        candidates,
        key=lambda row: (
            row["exact_count_coverage"]["p95_mm"],
            row["exact_count_completion"]["supplement_count"],
        ),
    )


def infer_target_count(output_dir: str) -> int:
    path = os.path.join(output_dir, "final_geometry_coverage_audit.csv")
    with open(path, newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    for key in ("expected_predicted_terminals", "predicted_terminal_segments"):
        text = row.get(key, "").strip()
        if text and text.lower() != "none":
            return int(float(text))
    raise ValueError(f"cannot infer target count from {path}")


def read_run_metadata(output_dir: str):
    path = os.path.join(output_dir, "run_metadata.txt")
    if not os.path.isfile(path):
        return {}, None
    metadata = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            metadata[key.strip()] = value.strip()
    return metadata, path


def normalize_sampling_method(method: str) -> str:
    text = method.strip().lower()
    aliases = {
        "deterministic": "deterministic",
        "systematic": "deterministic",
        "quadrature": "deterministic",
        "bcc": "bcc",
        "body_centered_cubic": "bcc",
        "truncated_octahedral": "bcc",
    }
    if text not in aliases:
        raise ValueError(
            f"cannot reconstruct sampling method {method!r}; expected deterministic or bcc"
        )
    return aliases[text]


def infer_sampling_method(output_dir: str):
    metadata, path = read_run_metadata(output_dir)
    value = metadata.get("target_sampling_method")
    if value:
        return normalize_sampling_method(value), path
    # Runs predating explicit metadata used deterministic quadrature.
    return "deterministic", path


def reconstruct_intended_targets(mask, target_count: int, method: str, *, workers: int):
    normalized = normalize_sampling_method(method)
    if normalized == "bcc":
        return reconstruct_bcc_domain_points(mask, target_count, workers=workers)
    return TargetReconstruction(
        points_cm=deterministic_domain_points(mask, target_count),
        method="deterministic",
        metadata={
            "rule": "systematic_foreground_voxel_quadrature",
            "pair_layout": "body_diagonal",
            "pair_offset_fraction": 1.0 / 6.0,
        },
    )


def parse_offsets(text: str):
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("at least one pair offset is required")
    if any(not 0.0 < value < 0.5 for value in values):
        raise ValueError("all pair offsets must lie strictly between 0 and 0.5")
    return values


def parse_layouts(text: str):
    values = [item.strip() for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("at least one pair layout is required")
    invalid = set(values).difference(("body_diagonal", "axis"))
    if invalid:
        raise ValueError(f"unknown pair layouts: {sorted(invalid)}")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", help="completed run output directory")
    parser.add_argument("--target-count", type=int)
    parser.add_argument("--audit-samples", type=int, default=200_000)
    parser.add_argument("--lattice-samples", type=int, default=1_000_000)
    parser.add_argument("--mask-bcc-phase-divisions", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--sampling-method",
        help="override run metadata (deterministic or bcc)",
    )
    parser.add_argument(
        "--pair-offsets",
        default="0.10,0.125,0.16666666666666666,0.20,0.25,0.30",
        help="comma-separated within-voxel body-diagonal offsets to benchmark",
    )
    parser.add_argument(
        "--pair-layouts",
        default="body_diagonal,axis",
        help="comma-separated pair layouts to benchmark",
    )
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)

    if args.audit_samples <= 0:
        parser.error("--audit-samples must be positive")
    if args.lattice_samples <= 0:
        parser.error("--lattice-samples must be positive")
    if args.mask_bcc_phase_divisions <= 0:
        parser.error("--mask-bcc-phase-divisions must be positive")
    if args.workers == 0:
        parser.error("--workers must be nonzero")
    target_count = args.target_count or infer_target_count(args.output_dir)
    if target_count <= 0:
        parser.error("target count must be positive")

    mask_path = AUDIT.default_mask_path(args.output_dir)
    arterial_path = AUDIT.default_arterial_csv(args.output_dir)
    mask = AUDIT.load_nrrd_mask(mask_path)
    audit_points = AUDIT.sample_mask_points(mask, args.audit_samples, args.seed)
    terminals = load_predicted_terminal_endpoints(arterial_path)
    if terminals.predicted_terminal_rows != target_count:
        raise ValueError(
            "predicted terminal count does not match target count: "
            f"{terminals.predicted_terminal_rows} != {target_count}"
        )

    inferred_method, metadata_path = infer_sampling_method(args.output_dir)
    sampling_method = normalize_sampling_method(args.sampling_method or inferred_method)
    reconstruction = reconstruct_intended_targets(
        mask, target_count, sampling_method, workers=args.workers
    )
    current_targets = reconstruction.points_cm
    audit_to_target = nearest_distances(audit_points, current_targets, workers=args.workers)
    audit_to_terminal = nearest_distances(
        audit_points, terminals.endpoints_cm, workers=args.workers
    )
    target_to_terminal = nearest_distances(
        current_targets, terminals.endpoints_cm, workers=args.workers
    )
    terminal_to_target = nearest_distances(
        terminals.endpoints_cm, current_targets, workers=args.workers
    )

    voxel_volume_cm3 = abs(float(np.linalg.det(mask.directions_cm)))
    volume_cm3 = int(np.count_nonzero(mask.mask)) * voxel_volume_cm3
    sphere_radius_mm = 10.0 * (3.0 * volume_cm3 / (4.0 * math.pi * target_count)) ** (
        1.0 / 3.0
    )
    sphere_union_p95_lower_bound_mm = sphere_radius_mm * (0.95 ** (1.0 / 3.0))

    offset_benchmarks = []
    for layout in parse_layouts(args.pair_layouts):
        for offset in parse_offsets(args.pair_offsets):
            targets = deterministic_domain_points(
                mask,
                target_count,
                pair_offset=offset,
                pair_layout=layout,
            )
            distances = nearest_distances(audit_points, targets, workers=args.workers)
            offset_benchmarks.append(
                {
                    "pair_layout": layout,
                    "pair_offset_fraction": offset,
                    **distance_summary(distances),
                }
            )

    result = {
        "output_dir": os.path.abspath(args.output_dir),
        "target_mask": os.path.abspath(mask_path),
        "arterial_csv": os.path.abspath(arterial_path),
        "target_count": target_count,
        "target_sampling_method": reconstruction.method,
        "target_sampling_metadata": reconstruction.metadata,
        "run_metadata": os.path.abspath(metadata_path) if metadata_path else None,
        "target_voxels": int(np.count_nonzero(mask.mask)),
        "target_volume_cm3": volume_cm3,
        "voxel_volume_cm3": voxel_volume_cm3,
        "equivalent_sphere_radius_mm": sphere_radius_mm,
        "sphere_union_p95_lower_bound_mm": sphere_union_p95_lower_bound_mm,
        "centered_cube_p95_mm": centered_cube_p95_mm(volume_cm3, target_count),
        "infinite_bcc_reference": infinite_bcc_reference(
            volume_cm3,
            target_count,
            args.lattice_samples,
            args.seed,
            workers=args.workers,
        ),
        "anatomical_bcc_references": anatomical_bcc_references(
            mask,
            volume_cm3,
            target_count,
            audit_points,
            phase_divisions=args.mask_bcc_phase_divisions,
            workers=args.workers,
        ),
        "segment_rows": terminals.segment_rows,
        "terminal_rows": terminals.terminal_rows,
        "predicted_terminal_rows": terminals.predicted_terminal_rows,
        "audit_to_intended_target": distance_summary(audit_to_target),
        "audit_to_predicted_terminal": distance_summary(audit_to_terminal),
        "intended_target_to_predicted_terminal": distance_summary(target_to_terminal),
        "predicted_terminal_to_intended_target": distance_summary(terminal_to_target),
        "pair_offset_benchmarks": offset_benchmarks,
    }
    output_path = args.output_json or os.path.join(
        args.output_dir, "target_quadrature_analysis.json"
    )
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"[quadrature-audit] wrote {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
