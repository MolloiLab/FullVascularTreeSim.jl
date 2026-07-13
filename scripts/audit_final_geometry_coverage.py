#!/usr/bin/env python3
"""Independent, exact final-arterial-geometry acceptance audit.

The audit reads the CSV that FlowSim would consume, not the compact Julia tree.
It validates the complete parent graph while streaming, then measures iid
uniform target-tissue samples against every arterial segment. Long CSV rows are
split into bounded collinear primitives for indexing only; this does not alter
their geometry.

Nearest-segment distances are exact up to floating-point arithmetic. For a
primitive with midpoint m and half-length h,

    distance(point, primitive) >= max(distance(point, m) - h, 0).

After evaluating the k nearest primitive midpoints, the search stops only when
the kth midpoint distance proves that no unqueried primitive can improve the
best exact point-segment distance. Coverage acceptance uses a two-sided
Dvoretzky-Kiefer-Wolfowitz (DKW) confidence band.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
import tempfile
from dataclasses import dataclass
from typing import Iterable

np = None
cKDTree = None

VECTOR_RE = re.compile(r"\(([^)]*)\)|none", re.IGNORECASE)


def require_numeric_deps() -> None:
    global np, cKDTree
    if np is None:
        try:
            import numpy as _np
        except Exception as exc:  # pragma: no cover - host dependent
            raise RuntimeError(f"NumPy is required for this audit: {exc}") from exc
        np = _np
    if cKDTree is None:
        try:
            from scipy.spatial import cKDTree as _cKDTree
        except Exception as exc:  # pragma: no cover - host dependent
            raise RuntimeError(f"SciPy cKDTree is required for this audit: {exc}") from exc
        cKDTree = _cKDTree


@dataclass(frozen=True)
class NrrdMask:
    mask: object
    origin_cm: object
    directions_cm: object
    raw_path: str


@dataclass(frozen=True)
class GeometryFiles:
    midpoint_path: str
    half_vector_path: str
    parent_path: str
    predicted_path: str
    primitive_count: int
    selected_segment_rows: int
    max_primitive_half_length_cm: float
    streaming_stats: dict[str, object]


def _parse_header(path: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as handle:
        magic = handle.readline().strip()
        if not magic.startswith("NRRD"):
            raise ValueError(f"{path} is not an NRRD/NHDR header")
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            fields[key.strip().lower()] = value.strip()
    return fields


def _parse_vector(text: str):
    text = text.strip()
    if not (text.startswith("(") and text.endswith(")")):
        raise ValueError(f"expected vector in parentheses, got {text!r}")
    return np.asarray(
        [float(part.strip()) for part in text[1:-1].split(",")],
        dtype=np.float64,
    )


def _parse_space_directions(text: str):
    vectors = []
    for match in VECTOR_RE.finditer(text):
        token = match.group(0)
        vectors.append(
            np.zeros(3, dtype=np.float64)
            if token.lower() == "none"
            else _parse_vector(token)
        )
    if len(vectors) != 3:
        raise ValueError(f"expected 3 space directions, got {len(vectors)}")
    return np.column_stack(vectors)


def _dtype_from_nrrd(fields: dict[str, str]):
    text = fields.get("type", "uchar").strip().lower()
    mapping = {
        "uchar": "u1",
        "unsigned char": "u1",
        "uint8": "u1",
        "uint8_t": "u1",
        "short": "i2",
        "short int": "i2",
        "int16": "i2",
        "uint16": "u2",
        "ushort": "u2",
        "unsigned short": "u2",
        "int": "i4",
        "int32": "i4",
        "uint": "u4",
        "uint32": "u4",
        "float": "f4",
        "double": "f8",
    }
    if text not in mapping:
        raise ValueError(f"unsupported NRRD type {text!r}")
    dtype = np.dtype(mapping[text])
    endian = fields.get("endian", "little").strip().lower()
    if dtype.itemsize > 1:
        dtype = dtype.newbyteorder("<" if endian == "little" else ">")
    return dtype


def load_nrrd_mask(nhdr_path: str) -> NrrdMask:
    fields = _parse_header(nhdr_path)
    if fields.get("encoding", "raw").strip().lower() != "raw":
        raise ValueError("only raw-encoded detached NRRD/NHDR masks are supported")
    sizes = tuple(int(part) for part in fields["sizes"].split())
    if len(sizes) != 3:
        raise ValueError(f"expected a 3D mask, got sizes {sizes}")
    raw_name = fields.get("data file")
    if not raw_name:
        raise ValueError("NHDR is missing `data file`")
    raw_path = (
        raw_name
        if os.path.isabs(raw_name)
        else os.path.join(os.path.dirname(nhdr_path), raw_name)
    )
    data = np.fromfile(raw_path, dtype=_dtype_from_nrrd(fields))
    expected = int(np.prod(sizes))
    if data.size != expected:
        raise ValueError(f"{raw_path} has {data.size} voxels, expected {expected}")
    mask = data.reshape(sizes, order="F") > 0
    return NrrdMask(
        mask=mask,
        origin_cm=_parse_vector(fields["space origin"]) / 10.0,
        directions_cm=_parse_space_directions(fields["space directions"]) / 10.0,
        raw_path=raw_path,
    )


def sample_mask_points(mask: NrrdMask, count: int, seed: int):
    foreground = np.flatnonzero(mask.mask)
    if foreground.size == 0:
        raise ValueError("target mask has no foreground voxels")
    rng = np.random.default_rng(seed)
    chosen_flat = foreground[rng.integers(0, foreground.size, size=count)]
    indices = np.column_stack(
        np.unravel_index(chosen_flat, mask.mask.shape, order="C")
    ).astype(np.float64)
    # NRRD space origin is the center of sample index (0,0,0). Uniform jitter
    # over [-0.5, 0.5)^3 therefore samples physical voxel volume uniformly.
    indices += rng.random((count, 3), dtype=np.float64) - 0.5
    return mask.origin_cm[None, :] + indices @ mask.directions_cm.T


def _find_one(patterns: Iterable[str], label: str) -> str:
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(glob.glob(pattern))
    matches = sorted(set(matches))
    if not matches:
        raise FileNotFoundError(f"could not find {label}")
    if len(matches) > 1:
        raise FileExistsError(f"multiple {label} candidates: {matches}")
    return matches[0]


def default_mask_path(output_dir: str) -> str:
    return _find_one(
        [
            os.path.join(output_dir, "right_leg_target_tissue_mask.nhdr"),
            os.path.join(output_dir, "*target*tissue*mask*.nhdr"),
            os.path.join(output_dir, "*target*mask*.nhdr"),
        ],
        "target mask NHDR",
    )


def default_arterial_csv(output_dir: str) -> str:
    return _find_one(
        [
            os.path.join(output_dir, "xcat_right_leg_corrected_*_arterial_segments.csv"),
            os.path.join(output_dir, "*arterial_segments.csv"),
        ],
        "arterial segment CSV",
    )


def _flush_array(handle, buffer, used: int) -> int:
    if used:
        buffer[:used].tofile(handle)
    return 0


def stream_geometry_index(
    csv_path: str,
    temp_dir: str,
    *,
    segment_stride: int,
    max_diameter_um: float | None,
    max_segment_rows: int | None,
    max_primitive_length_cm: float,
    degenerate_length_cm: float,
    buffer_rows: int = 200_000,
) -> GeometryFiles:
    midpoint_path = os.path.join(temp_dir, "primitive_midpoints.f64")
    half_vector_path = os.path.join(temp_dir, "primitive_half_vectors.f64")
    parent_path = os.path.join(temp_dir, "segment_parents.i64")
    predicted_path = os.path.join(temp_dir, "segment_predicted.u8")
    midpoint_buffer = np.empty((buffer_rows, 3), dtype=np.float64)
    half_buffer = np.empty((buffer_rows, 3), dtype=np.float64)
    parent_buffer = np.empty(buffer_rows, dtype=np.int64)
    predicted_buffer = np.empty(buffer_rows, dtype=np.uint8)
    primitive_used = 0
    parent_used = 0
    predicted_used = 0

    row_count = 0
    selected_rows = 0
    primitive_count = 0
    contiguous_id_errors = 0
    parent_order_errors = 0
    invalid_numeric_rows = 0
    nonpositive_diameter_rows = 0
    degenerate_segments = 0
    length_column_mismatches = 0
    vein_labeled_rows = 0
    max_length_to_diameter = 0.0
    max_segment_length_cm = 0.0
    max_half_length_cm = 0.0

    with open(midpoint_path, "wb") as midpoint_file, open(
        half_vector_path, "wb"
    ) as half_file, open(parent_path, "wb") as parent_file, open(
        predicted_path, "wb"
    ) as predicted_file, open(
        csv_path, newline="", encoding="utf-8"
    ) as csv_file:
        reader = csv.reader(csv_file)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"{csv_path} is empty") from exc
        columns = {name: index for index, name in enumerate(header)}
        required = (
            "segment_id",
            "parent_segment_id",
            "x1_cm",
            "y1_cm",
            "z1_cm",
            "x2_cm",
            "y2_cm",
            "z2_cm",
            "diameter_um",
        )
        missing = [name for name in required if name not in columns]
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {', '.join(missing)}")

        for row in reader:
            row_count += 1
            try:
                segment_id = int(row[columns["segment_id"]])
                parent_id = int(row[columns["parent_segment_id"]])
            except (ValueError, IndexError) as exc:
                raise ValueError(f"invalid ids on CSV data row {row_count + 1}") from exc
            contiguous_id_errors += segment_id != row_count
            parent_order_errors += parent_id < 0 or parent_id >= segment_id
            parent_buffer[parent_used] = parent_id
            parent_used += 1
            if parent_used == buffer_rows:
                parent_used = _flush_array(parent_file, parent_buffer, parent_used)
            label = row[columns["label"]].strip().lower() if "label" in columns else ""
            predicted_buffer[predicted_used] = label in ("grown", "subdivided")
            predicted_used += 1
            if predicted_used == buffer_rows:
                predicted_used = _flush_array(
                    predicted_file, predicted_buffer, predicted_used
                )

            try:
                start = np.asarray(
                    [
                        float(row[columns["x1_cm"]]),
                        float(row[columns["y1_cm"]]),
                        float(row[columns["z1_cm"]]),
                    ],
                    dtype=np.float64,
                )
                end = np.asarray(
                    [
                        float(row[columns["x2_cm"]]),
                        float(row[columns["y2_cm"]]),
                        float(row[columns["z2_cm"]]),
                    ],
                    dtype=np.float64,
                )
                diameter_um = float(row[columns["diameter_um"]])
            except (ValueError, IndexError) as exc:
                raise ValueError(f"invalid geometry on CSV data row {row_count + 1}") from exc

            finite = bool(np.all(np.isfinite(start)) and np.all(np.isfinite(end)))
            finite = finite and math.isfinite(diameter_um)
            if not finite:
                invalid_numeric_rows += 1
                continue
            nonpositive_diameter_rows += diameter_um <= 0.0
            vector = end - start
            length_cm = float(np.linalg.norm(vector))
            max_segment_length_cm = max(max_segment_length_cm, length_cm)
            degenerate_segments += length_cm <= degenerate_length_cm
            if diameter_um > 0.0:
                max_length_to_diameter = max(
                    max_length_to_diameter, length_cm / (diameter_um / 10_000.0)
                )
            if "length_mm" in columns:
                try:
                    stated_length_mm = float(row[columns["length_mm"]])
                    tolerance_mm = max(1e-6, 1e-6 * max(abs(stated_length_mm), 1.0))
                    length_column_mismatches += (
                        not math.isfinite(stated_length_mm)
                        or abs(stated_length_mm - 10.0 * length_cm) > tolerance_mm
                    )
                except (ValueError, IndexError):
                    length_column_mismatches += 1
            if "vein" in label:
                vein_labeled_rows += 1

            selected = (row_count - 1) % segment_stride == 0
            selected = selected and (
                max_diameter_um is None or diameter_um <= max_diameter_um
            )
            selected = selected and (
                max_segment_rows is None or selected_rows < max_segment_rows
            )
            if not selected:
                continue
            selected_rows += 1
            pieces = max(1, int(math.ceil(length_cm / max_primitive_length_cm - 1e-12)))
            half_vector = vector / (2.0 * pieces)
            half_length = length_cm / (2.0 * pieces)
            max_half_length_cm = max(max_half_length_cm, half_length)
            for piece in range(pieces):
                midpoint_buffer[primitive_used] = start + ((piece + 0.5) / pieces) * vector
                half_buffer[primitive_used] = half_vector
                primitive_used += 1
                primitive_count += 1
                if primitive_used == buffer_rows:
                    primitive_used = _flush_array(
                        midpoint_file, midpoint_buffer, primitive_used
                    )
                    _flush_array(half_file, half_buffer, buffer_rows)

            if row_count % 1_000_000 == 0:
                print(
                    f"[audit-index] rows={row_count} selected={selected_rows} "
                    f"primitives={primitive_count}",
                    flush=True,
                )

        _flush_array(midpoint_file, midpoint_buffer, primitive_used)
        _flush_array(half_file, half_buffer, primitive_used)
        _flush_array(parent_file, parent_buffer, parent_used)
        _flush_array(predicted_file, predicted_buffer, predicted_used)

    if row_count == 0:
        raise ValueError(f"{csv_path} has no segment rows")
    if primitive_count == 0:
        raise ValueError("no geometry rows were selected for coverage")
    return GeometryFiles(
        midpoint_path=midpoint_path,
        half_vector_path=half_vector_path,
        parent_path=parent_path,
        predicted_path=predicted_path,
        primitive_count=primitive_count,
        selected_segment_rows=selected_rows,
        max_primitive_half_length_cm=max_half_length_cm,
        streaming_stats={
            "segment_rows": row_count,
            "contiguous_id_errors": contiguous_id_errors,
            "parent_order_errors": parent_order_errors,
            "invalid_numeric_rows": invalid_numeric_rows,
            "nonpositive_diameter_rows": nonpositive_diameter_rows,
            "degenerate_segments": degenerate_segments,
            "length_column_mismatches": length_column_mismatches,
            "vein_labeled_rows": vein_labeled_rows,
            "max_length_to_diameter": max_length_to_diameter,
            "max_segment_length_mm": 10.0 * max_segment_length_cm,
        },
    )


def complete_topology_audit(
    geometry: GeometryFiles,
    temp_dir: str,
    *,
    max_children_allowed: int,
    max_length_to_diameter_allowed: float,
) -> dict[str, object]:
    segment_count = int(geometry.streaming_stats["segment_rows"])
    parents = np.memmap(
        geometry.parent_path, dtype=np.int64, mode="r", shape=(segment_count,)
    )
    predicted = np.memmap(
        geometry.predicted_path, dtype=np.uint8, mode="r", shape=(segment_count,)
    )
    child_path = os.path.join(temp_dir, "segment_child_counts.u32")
    child_counts = np.memmap(
        child_path, dtype=np.uint32, mode="w+", shape=(segment_count + 1,)
    )
    child_counts[:] = 0
    chunk = 1_000_000
    for lo in range(0, segment_count, chunk):
        parent_chunk = np.asarray(parents[lo : min(lo + chunk, segment_count)])
        positive = parent_chunk[(parent_chunk > 0) & (parent_chunk <= segment_count)]
        if positive.size:
            np.add.at(child_counts, positive, 1)
    child_counts.flush()
    real_counts = child_counts[1:]
    roots = int(np.count_nonzero(parents == 0))
    terminals = int(np.count_nonzero(real_counts == 0))
    predicted_terminals = int(np.count_nonzero((real_counts == 0) & (predicted > 0)))
    fixed_terminals = terminals - predicted_terminals
    unary = int(np.count_nonzero(real_counts == 1))
    branchpoints = int(np.count_nonzero(real_counts == 2))
    max_children = int(real_counts.max(initial=0))
    multifurcations = int(np.count_nonzero(real_counts > max_children_allowed))
    stats = dict(geometry.streaming_stats)
    topology_valid = (
        stats["contiguous_id_errors"] == 0
        and stats["parent_order_errors"] == 0
        and stats["invalid_numeric_rows"] == 0
        and stats["nonpositive_diameter_rows"] == 0
        and stats["degenerate_segments"] == 0
        and stats["length_column_mismatches"] == 0
        and stats["vein_labeled_rows"] == 0
        and roots == 1
        and multifurcations == 0
        and float(stats["max_length_to_diameter"])
        <= max_length_to_diameter_allowed * (1.0 + 1e-5)
    )
    stats.update(
        {
            "root_segments": roots,
            "terminal_segments": terminals,
            "predicted_terminal_segments": predicted_terminals,
            "fixed_terminal_segments": fixed_terminals,
            "unary_segments": unary,
            "binary_branchpoints": branchpoints,
            "max_children": max_children,
            "multifurcations": multifurcations,
            "max_children_allowed": max_children_allowed,
            "max_length_to_diameter_allowed": max_length_to_diameter_allowed,
            "single_connected_graph": roots == 1
            and stats["contiguous_id_errors"] == 0
            and stats["parent_order_errors"] == 0,
            "topology_valid": topology_valid,
        }
    )
    del real_counts, child_counts, parents, predicted
    return stats


def _candidate_segment_distances(points, midpoint_map, half_map, indices):
    centers = np.asarray(midpoint_map[indices])
    halves = np.asarray(half_map[indices])
    starts = centers - halves
    vectors = 2.0 * halves
    relative = points[:, None, :] - starts
    denominator = np.einsum("...i,...i->...", vectors, vectors)
    numerator = np.einsum("...i,...i->...", relative, vectors)
    with np.errstate(divide="ignore", invalid="ignore"):
        parameter = numerator / denominator
    parameter = np.nan_to_num(parameter, nan=0.0, posinf=0.0, neginf=0.0)
    parameter = np.clip(parameter, 0.0, 1.0)
    closest = starts + parameter[..., None] * vectors
    return np.linalg.norm(points[:, None, :] - closest, axis=2)


def exact_coverage_distances(
    points_cm,
    geometry: GeometryFiles,
    *,
    initial_candidate_k: int,
    batch_size: int,
    workers: int,
):
    primitive_count = geometry.primitive_count
    midpoint_map = np.memmap(
        geometry.midpoint_path,
        dtype=np.float64,
        mode="r",
        shape=(primitive_count, 3),
    )
    half_map = np.memmap(
        geometry.half_vector_path,
        dtype=np.float64,
        mode="r",
        shape=(primitive_count, 3),
    )
    print(f"[audit] building exact midpoint index for {primitive_count} primitives")
    tree = cKDTree(midpoint_map, compact_nodes=True, balanced_tree=True, copy_data=False)
    result = np.empty(len(points_cm), dtype=np.float64)
    largest_k = 0
    total_point_queries = 0
    for lo in range(0, len(points_cm), batch_size):
        hi = min(lo + batch_size, len(points_cm))
        batch = points_cm[lo:hi]
        unresolved = np.arange(len(batch), dtype=np.int64)
        k = min(max(1, initial_candidate_k), primitive_count)
        while unresolved.size:
            query_points = batch[unresolved]
            midpoint_distance, indices = tree.query(
                query_points, k=k, workers=workers
            )
            if k == 1:
                midpoint_distance = midpoint_distance[:, None]
                indices = indices[:, None]
            exact = _candidate_segment_distances(
                query_points, midpoint_map, half_map, indices
            )
            best = np.min(exact, axis=1)
            certified = np.ones(len(unresolved), dtype=bool) if k == primitive_count else (
                midpoint_distance[:, -1]
                >= best + geometry.max_primitive_half_length_cm
            )
            result[lo + unresolved[certified]] = best[certified]
            total_point_queries += len(unresolved) * k
            largest_k = max(largest_k, k)
            unresolved = unresolved[~certified]
            if unresolved.size:
                next_k = min(2 * k, primitive_count)
                if next_k == k:
                    raise RuntimeError("exact nearest-segment certification failed to converge")
                k = next_k
        print(
            f"[audit-distance] points={hi}/{len(points_cm)} max_candidate_k={largest_k}",
            flush=True,
        )
    del tree, midpoint_map, half_map
    return result, {
        "max_candidate_k": largest_k,
        "mean_candidate_evaluations": total_point_queries / max(len(points_cm), 1),
    }


def summarize_with_dkw(dist_cm, confidence: float) -> dict[str, float]:
    dist_mm = np.sort(dist_cm * 10.0)
    sample_count = len(dist_mm)
    alpha = 1.0 - confidence
    epsilon = math.sqrt(math.log(2.0 / alpha) / (2.0 * sample_count))
    lower_probability = max(0.0, 0.95 - epsilon)
    upper_probability = min(1.0, 0.95 + epsilon)
    return {
        "sample_count": sample_count,
        "p50_mm": float(np.quantile(dist_mm, 0.50)),
        "p90_mm": float(np.quantile(dist_mm, 0.90)),
        "p95_mm": float(np.quantile(dist_mm, 0.95)),
        "p99_mm": float(np.quantile(dist_mm, 0.99)),
        "max_mm": float(dist_mm[-1]),
        "dkw_confidence": confidence,
        "dkw_epsilon": epsilon,
        "p95_dkw_lower_mm": float(np.quantile(dist_mm, lower_probability)),
        "p95_dkw_upper_mm": float(np.quantile(dist_mm, upper_probability)),
    }


def write_summary_csv(path: str, row: dict[str, object]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def _auto_p95_threshold_mm(mask: NrrdMask, terminals: int) -> float:
    if terminals <= 0:
        raise ValueError("cannot derive an automatic p95 threshold without terminals")
    voxel_volume_cm3 = abs(float(np.linalg.det(mask.directions_cm)))
    target_volume_cm3 = int(np.count_nonzero(mask.mask)) * voxel_volume_cm3
    radius_cm = (3.0 * target_volume_cm3 / (4.0 * math.pi * terminals)) ** (1.0 / 3.0)
    return 10.0 * radius_cm


def parse_p95_threshold(text: str | None, mask: NrrdMask, terminals: int) -> float | None:
    if text is None:
        return None
    if text.strip().lower() == "auto":
        return _auto_p95_threshold_mm(mask, terminals)
    value = float(text)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("--max-p95-mm must be positive, finite, or 'auto'")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", help="run output directory")
    parser.add_argument("--mask", help="target tissue mask NHDR")
    parser.add_argument("--arterial-csv", help="flow-facing arterial segment CSV")
    parser.add_argument("--target-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--segment-stride", type=int, default=1)
    parser.add_argument("--max-diameter-um", type=float, default=None)
    parser.add_argument("--max-segment-samples", type=int, default=None)
    parser.add_argument("--max-primitive-length-mm", type=float, default=1.0)
    parser.add_argument("--initial-candidate-k", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=5_000)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument(
        "--max-p95-mm",
        default=None,
        help="acceptance threshold for the DKW upper p95 bound, or 'auto'",
    )
    parser.add_argument("--max-children", type=int, default=2)
    parser.add_argument("--expected-terminals", type=int, default=None)
    parser.add_argument("--max-length-diameter-ratio", type=float, default=25.0)
    parser.add_argument("--degenerate-length-cm", type=float, default=1e-6)
    parser.add_argument("--allow-invalid-topology", action="store_true")
    parser.add_argument("--temp-dir", default=None)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--topology-output-csv", default=None)
    args = parser.parse_args(argv)

    if args.target_samples <= 0:
        parser.error("--target-samples must be positive")
    if args.segment_stride <= 0:
        parser.error("--segment-stride must be positive")
    if args.max_primitive_length_mm <= 0.0:
        parser.error("--max-primitive-length-mm must be positive")
    if args.initial_candidate_k <= 0 or args.batch_size <= 0:
        parser.error("candidate k and batch size must be positive")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be in (0,1)")
    if args.max_children < 1:
        parser.error("--max-children must be positive")
    if args.expected_terminals is not None and args.expected_terminals <= 0:
        parser.error("--expected-terminals must be positive")
    if args.max_length_diameter_ratio <= 0.0:
        parser.error("--max-length-diameter-ratio must be positive")

    require_numeric_deps()
    output_dir = os.path.abspath(args.output_dir)
    mask_path = os.path.abspath(args.mask or default_mask_path(output_dir))
    arterial_csv = os.path.abspath(args.arterial_csv or default_arterial_csv(output_dir))
    summary_csv = os.path.abspath(
        args.output_csv
        or os.path.join(output_dir, "final_geometry_coverage_audit.csv")
    )
    topology_csv = os.path.abspath(
        args.topology_output_csv
        or os.path.join(output_dir, "final_geometry_topology_audit.csv")
    )
    exact_geometry = (
        args.segment_stride == 1
        and args.max_diameter_um is None
        and args.max_segment_samples is None
    )
    if args.max_p95_mm is not None and not exact_geometry:
        parser.error("coverage acceptance requires all CSV rows without filters")

    print(f"[audit] mask={mask_path}")
    mask = load_nrrd_mask(mask_path)
    print(
        f"[audit] raw={mask.raw_path} foreground_voxels={int(mask.mask.sum())}",
        flush=True,
    )
    points = sample_mask_points(mask, args.target_samples, args.seed)
    temp_parent = os.path.abspath(args.temp_dir) if args.temp_dir else output_dir
    os.makedirs(temp_parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vts_final_audit_", dir=temp_parent) as temp_dir:
        print(f"[audit] arterial_csv={arterial_csv}")
        geometry = stream_geometry_index(
            arterial_csv,
            temp_dir,
            segment_stride=args.segment_stride,
            max_diameter_um=args.max_diameter_um,
            max_segment_rows=args.max_segment_samples,
            max_primitive_length_cm=args.max_primitive_length_mm / 10.0,
            degenerate_length_cm=args.degenerate_length_cm,
        )
        topology = complete_topology_audit(
            geometry,
            temp_dir,
            max_children_allowed=args.max_children,
            max_length_to_diameter_allowed=args.max_length_diameter_ratio,
        )
        write_summary_csv(
            topology_csv,
            {"output_dir": output_dir, "arterial_csv": arterial_csv, **topology},
        )
        print(
            f"[audit-topology] valid={topology['topology_valid']} "
            f"roots={topology['root_segments']} max_children={topology['max_children']} "
            f"terminals={topology['terminal_segments']} "
            f"predicted_terminals={topology['predicted_terminal_segments']}",
            flush=True,
        )
        distances_cm, search_stats = exact_coverage_distances(
            points,
            geometry,
            initial_candidate_k=args.initial_candidate_k,
            batch_size=args.batch_size,
            workers=args.workers,
        )
        coverage = summarize_with_dkw(distances_cm, args.confidence)
        p95_threshold_mm = parse_p95_threshold(
            args.max_p95_mm, mask, int(topology["predicted_terminal_segments"])
        )
        coverage_accepted = (
            p95_threshold_mm is None
            or coverage["p95_dkw_upper_mm"] <= p95_threshold_mm
        )
        terminal_count_accepted = (
            args.expected_terminals is None
            or int(topology["predicted_terminal_segments"]) == args.expected_terminals
        )
        accepted = (
            bool(topology["topology_valid"])
            and terminal_count_accepted
            and coverage_accepted
        )
        row: dict[str, object] = {
            "output_dir": output_dir,
            "mask": mask_path,
            "arterial_csv": arterial_csv,
            "exact_complete_geometry": exact_geometry,
            "sampling_distribution": "iid_uniform_target_voxel_volume",
            "target_samples": args.target_samples,
            "segment_stride": args.segment_stride,
            "selected_segment_rows": geometry.selected_segment_rows,
            "primitive_count": geometry.primitive_count,
            "max_primitive_length_mm": args.max_primitive_length_mm,
            "seed": args.seed,
            **coverage,
            **search_stats,
            "p95_acceptance_threshold_mm": p95_threshold_mm,
            "expected_predicted_terminals": args.expected_terminals,
            "terminal_count_accepted": terminal_count_accepted,
            "coverage_accepted": coverage_accepted,
            "topology_valid": topology["topology_valid"],
            "accepted": accepted,
        }
        write_summary_csv(summary_csv, row)

    print(f"[audit] coverage_csv={summary_csv}")
    print(f"[audit] topology_csv={topology_csv}")
    for key in ("p50_mm", "p90_mm", "p95_mm", "p95_dkw_upper_mm", "p99_mm", "max_mm"):
        print(f"{key}={coverage[key]:.6g}")
    if p95_threshold_mm is not None:
        print(f"p95_acceptance_threshold_mm={p95_threshold_mm:.6g}")
    if not topology["topology_valid"] and not args.allow_invalid_topology:
        print("[audit] FAIL: final arterial topology contract is invalid")
        return 2
    if not terminal_count_accepted:
        print(
            "[audit] FAIL: predicted terminal count does not match "
            f"the declared request ({topology['predicted_terminal_segments']} "
            f"!= {args.expected_terminals})"
        )
        return 4
    if not coverage_accepted:
        print("[audit] FAIL: DKW upper p95 bound exceeds acceptance threshold")
        return 3
    print("[audit] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
