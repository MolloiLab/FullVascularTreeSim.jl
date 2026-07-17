#!/usr/bin/env python3
"""Audit finite-radius clearance around streamed demand geometry.

Each ``subdivided`` CSV row inherits a chunk id from the first non-subdivided
parent above it. Rows with different chunk ids belong to different routed
terminal beds and have no legitimate common junction. This audit uses a
reach-binned midpoint KD-tree broad phase followed by exact segment-segment
distance, and rejects any cross-chunk capsule pair whose centerline distance is
smaller than the sum of vessel radii. Generated rows are also checked against
the compact tree. A generated branch may initially occupy only the connected
union of direct-upstream compact capsules that contains its chunk origin. That
permission propagates exactly along the generated path and ends once the path
leaves the union; later re-entry, sibling overlap, and terminal leaves that
never leave the parent lumen are violations.
"""

from __future__ import annotations

import argparse
import array
import csv
import json
import math
import os

import numpy as np
from scipy.spatial import cKDTree


def _as_matrix(values: array.array):
    return np.frombuffer(values, dtype=np.float64).reshape((-1, 3))


def load_generated_segments(csv_path: str):
    starts = array.array("d")
    ends = array.array("d")
    radii = array.array("d")
    segment_ids = array.array("q")
    generated_parent_ids = array.array("q")
    generated_chunks = array.array("q")
    compact_starts = array.array("d")
    compact_ends = array.array("d")
    compact_radii = array.array("d")
    compact_segment_ids = array.array("q")
    compact_parent_ids = array.array("q")
    compact_lengths_cm = array.array("d")
    compact_predicted = bytearray()
    compact_labels = []
    all_chunks = array.array("q")
    all_parent_ids = array.array("q")
    all_depth_end_cm = array.array("d")
    all_generated = bytearray()
    total_rows = 0

    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "segment_id",
            "parent_segment_id",
            "x1_cm",
            "y1_cm",
            "z1_cm",
            "x2_cm",
            "y2_cm",
            "z2_cm",
            "diameter_um",
            "label",
        }
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"arterial CSV is missing columns: {sorted(missing)}")
        for row in reader:
            total_rows += 1
            segment_id = int(row["segment_id"])
            if segment_id != total_rows:
                raise ValueError(
                    f"segment ids are not contiguous at row {total_rows}: {segment_id}"
                )
            parent_id = int(row["parent_segment_id"])
            if parent_id < 0 or parent_id >= segment_id:
                raise ValueError(f"invalid parent {parent_id} for segment {segment_id}")
            diameter_um = float(row["diameter_um"])
            if not math.isfinite(diameter_um) or diameter_um <= 0.0:
                raise ValueError(
                    f"segment {segment_id} has invalid diameter {diameter_um}"
                )
            is_generated = row["label"].strip().lower() == "subdivided"
            start = (
                float(row["x1_cm"]),
                float(row["y1_cm"]),
                float(row["z1_cm"]),
            )
            end = (
                float(row["x2_cm"]),
                float(row["y2_cm"]),
                float(row["z2_cm"]),
            )
            segment_length_cm = math.sqrt(
                sum((end[axis] - start[axis]) ** 2 for axis in range(3))
            )
            parent_depth_cm = (
                all_depth_end_cm[parent_id - 1] if parent_id > 0 else 0.0
            )
            if is_generated:
                if parent_id <= 0:
                    raise ValueError(
                        f"subdivided segment {segment_id} has no compact-tree parent"
                    )
                parent0 = parent_id - 1
                chunk_id = (
                    int(all_chunks[parent0])
                    if all_generated[parent0]
                    else parent_id
                )
                if chunk_id <= 0:
                    raise ValueError(f"could not identify chunk for segment {segment_id}")
                starts.extend(start)
                ends.extend(end)
                radii.append(0.5 * diameter_um / 1.0e4)
                segment_ids.append(segment_id)
                generated_parent_ids.append(parent_id)
                generated_chunks.append(chunk_id)
            else:
                chunk_id = 0
                compact_starts.extend(start)
                compact_ends.extend(end)
                compact_radii.append(0.5 * diameter_um / 1.0e4)
                compact_segment_ids.append(segment_id)
                compact_parent_ids.append(parent_id)
                compact_lengths_cm.append(
                    float(row["length_mm"]) / 10.0
                    if row.get("length_mm")
                    else segment_length_cm
                )
                compact_predicted.append(row["label"].strip().lower() == "grown")
                compact_labels.append(row["label"].strip().lower())
            all_chunks.append(chunk_id)
            all_parent_ids.append(parent_id)
            all_depth_end_cm.append(parent_depth_cm + segment_length_cm)
            all_generated.append(is_generated)

    compact_segment_ids_array = np.frombuffer(compact_segment_ids, dtype=np.int64)
    compact_parent_ids_array = np.frombuffer(compact_parent_ids, dtype=np.int64)
    compact_radii_array = np.frombuffer(compact_radii, dtype=np.float64)
    compact_logical_ids, compact_logical_mapping_source = (
        _load_compact_logical_ids(
            csv_path,
            compact_segment_ids_array,
            compact_parent_ids_array,
            np.frombuffer(compact_lengths_cm, dtype=np.float64),
            compact_radii_array,
            tuple(compact_labels),
        )
    )

    return {
        "starts_cm": _as_matrix(starts),
        "ends_cm": _as_matrix(ends),
        "radii_cm": np.frombuffer(radii, dtype=np.float64),
        "segment_ids": np.frombuffer(segment_ids, dtype=np.int64),
        "parent_ids": np.frombuffer(generated_parent_ids, dtype=np.int64),
        "chunk_ids": np.frombuffer(generated_chunks, dtype=np.int64),
        "compact_starts_cm": _as_matrix(compact_starts),
        "compact_ends_cm": _as_matrix(compact_ends),
        "compact_radii_cm": compact_radii_array,
        "compact_segment_ids": compact_segment_ids_array,
        "compact_parent_ids": compact_parent_ids_array,
        "compact_logical_ids": compact_logical_ids,
        "compact_logical_mapping_source": compact_logical_mapping_source,
        "compact_predicted": np.frombuffer(
            compact_predicted, dtype=np.uint8
        ).astype(bool),
        "compact_labels": tuple(compact_labels),
        "all_parent_ids": np.frombuffer(all_parent_ids, dtype=np.int64),
        "all_depth_end_cm": np.frombuffer(all_depth_end_cm, dtype=np.float64),
        "all_generated": np.frombuffer(all_generated, dtype=np.uint8).astype(bool),
        "total_rows": total_rows,
    }


def _load_compact_logical_ids(
    arterial_csv,
    compact_segment_ids,
    compact_parent_ids,
    compact_lengths_cm,
    compact_radii_cm,
    compact_labels,
):
    suffix = "_arterial_segments.csv"
    topology_path = (
        arterial_csv[: -len(suffix)] + "_topology_audit.csv"
        if arterial_csv.endswith(suffix)
        else ""
    )
    if not topology_path:
        return compact_segment_ids.copy(), None
    if not os.path.isfile(topology_path):
        raise ValueError(
            "flow-facing arterial exports require the companion unsplit "
            f"topology audit: {topology_path}"
        )

    with open(topology_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "segment_id",
        "parent_segment_id",
        "length_mm",
        "diameter_um",
        "label",
    }
    if not rows:
        raise ValueError(f"compact topology audit is empty: {topology_path}")
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(
            f"compact topology audit is missing columns: {sorted(missing)}"
        )

    logical_by_id = {}
    children = {}
    roots = []
    for row in rows:
        segment_id = int(row["segment_id"])
        parent_id = int(row["parent_segment_id"])
        if segment_id in logical_by_id:
            raise ValueError(f"duplicate compact logical segment {segment_id}")
        logical_by_id[segment_id] = row
        children.setdefault(segment_id, [])
        if parent_id > 0:
            children.setdefault(parent_id, []).append(segment_id)
        else:
            roots.append(segment_id)
    for values in children.values():
        values.sort()
    roots.sort()

    logical_order = []
    queue = list(roots)
    head = 0
    while head < len(queue):
        segment_id = queue[head]
        head += 1
        logical_order.append(segment_id)
        queue.extend(children.get(segment_id, ()))
    if len(logical_order) != len(rows):
        raise ValueError("compact topology audit is cyclic or disconnected from its roots")

    logical_last_physical_id = {}
    physical_logical_ids = np.zeros(len(compact_segment_ids), dtype=np.int64)
    cursor = 0
    for logical_id in logical_order:
        row = logical_by_id[logical_id]
        logical_parent = int(row["parent_segment_id"])
        expected_parent = (
            logical_last_physical_id[logical_parent]
            if logical_parent > 0
            else 0
        )
        logical_length_cm = float(row["length_mm"]) / 10.0
        logical_radius_cm = 0.5 * float(row["diameter_um"]) / 1.0e4
        logical_label = row["label"].strip().lower()
        length_tolerance_cm = max(
            1.0e-6, 128.0 * np.finfo(np.float64).eps * max(logical_length_cm, 1.0)
        )
        accumulated_cm = 0.0
        first_piece = True
        while accumulated_cm < logical_length_cm - length_tolerance_cm:
            if cursor >= len(compact_segment_ids):
                raise ValueError(
                    f"compact CSV ended while reconstructing logical segment {logical_id}"
                )
            physical_id = int(compact_segment_ids[cursor])
            physical_parent = int(compact_parent_ids[cursor])
            required_parent = expected_parent if first_piece else physical_id - 1
            if physical_parent != required_parent:
                raise ValueError(
                    f"logical segment {logical_id} expected physical parent "
                    f"{required_parent}, got {physical_parent}"
                )
            if compact_labels[cursor] != logical_label:
                raise ValueError(
                    f"logical segment {logical_id} label does not match physical row "
                    f"{physical_id}"
                )
            if not math.isclose(
                compact_radii_cm[cursor],
                logical_radius_cm,
                rel_tol=1.0e-8,
                abs_tol=5.0e-11,
            ):
                raise ValueError(
                    f"logical segment {logical_id} radius does not match physical row "
                    f"{physical_id}"
                )
            physical_logical_ids[cursor] = logical_id
            accumulated_cm += compact_lengths_cm[cursor]
            logical_last_physical_id[logical_id] = physical_id
            cursor += 1
            first_piece = False
        if first_piece or abs(accumulated_cm - logical_length_cm) > length_tolerance_cm:
            raise ValueError(
                f"logical segment {logical_id} length {logical_length_cm} cm was "
                f"reconstructed as {accumulated_cm} cm"
            )
    if cursor != len(compact_segment_ids):
        raise ValueError(
            f"{len(compact_segment_ids) - cursor} compact physical rows were not "
            "mapped to the topology audit"
        )
    return physical_logical_ids, os.path.abspath(topology_path)


def segment_segment_distance(a0, a1, b0, b1):
    """Exact Euclidean distance between two finite 3D segments."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    uu = float(u @ u)
    uv = float(u @ v)
    vv = float(v @ v)
    uw = float(u @ w)
    vw = float(v @ w)
    determinant = uu * vv - uv * uv
    tolerance = 64.0 * np.finfo(np.float64).eps * max(uu * vv, 1.0)

    if determinant <= tolerance:
        s_numerator = 0.0
        s_denominator = 1.0
        t_numerator = vw
        t_denominator = vv
    else:
        s_numerator = uv * vw - vv * uw
        t_numerator = uu * vw - uv * uw
        s_denominator = determinant
        t_denominator = determinant
        if s_numerator < 0.0:
            s_numerator = 0.0
            t_numerator = vw
            t_denominator = vv
        elif s_numerator > s_denominator:
            s_numerator = s_denominator
            t_numerator = vw + uv
            t_denominator = vv

    if t_numerator < 0.0:
        t_numerator = 0.0
        if -uw < 0.0:
            s_numerator = 0.0
            s_denominator = 1.0
        elif -uw > uu:
            s_numerator = s_denominator
        else:
            s_numerator = -uw
            s_denominator = uu
    elif t_numerator > t_denominator:
        t_numerator = t_denominator
        if -uw + uv < 0.0:
            s_numerator = 0.0
            s_denominator = 1.0
        elif -uw + uv > uu:
            s_numerator = s_denominator
        else:
            s_numerator = -uw + uv
            s_denominator = uu

    s = 0.0 if abs(s_numerator) <= tolerance else s_numerator / s_denominator
    t = 0.0 if abs(t_numerator) <= tolerance else t_numerator / t_denominator
    return float(np.linalg.norm(w + s * u - t * v))


def _point_segment_distance(point, start, stop):
    direction = stop - start
    length_squared = float(direction @ direction)
    if length_squared <= 0.0:
        return float(np.linalg.norm(point - start))
    parameter = float(
        np.clip(((point - start) @ direction) / length_squared, 0.0, 1.0)
    )
    return float(np.linalg.norm(point - (start + parameter * direction)))


def _quadratic_sublevel_interval(offset, direction, radius_cm):
    quadratic = float(direction @ direction)
    linear = 2.0 * float(offset @ direction)
    constant = float(offset @ offset) - radius_cm**2
    scale = max(quadratic, abs(linear), abs(constant), radius_cm**2, 1.0)
    tolerance = 128.0 * np.finfo(np.float64).eps * scale
    if quadratic <= tolerance:
        return (0.0, 1.0) if constant <= tolerance else None
    discriminant = linear**2 - 4.0 * quadratic * constant
    if discriminant < -tolerance:
        return None
    root = math.sqrt(max(discriminant, 0.0))
    lo = max(0.0, (-linear - root) / (2.0 * quadratic))
    hi = min(1.0, (-linear + root) / (2.0 * quadratic))
    return (lo, hi) if lo <= hi + 128.0 * np.finfo(np.float64).eps else None


def _segment_capsule_parameter_interval(
    candidate_start,
    candidate_end,
    obstacle_start,
    obstacle_end,
    clearance_cm,
):
    """Return the candidate parameter interval inside one convex capsule."""
    direction = candidate_end - candidate_start
    intervals = []
    for center in (obstacle_start, obstacle_end):
        interval = _quadratic_sublevel_interval(
            candidate_start - center, direction, clearance_cm
        )
        if interval is not None:
            intervals.append(interval)

    obstacle_direction = obstacle_end - obstacle_start
    obstacle_length_squared = float(obstacle_direction @ obstacle_direction)
    if obstacle_length_squared > 1.0e-12:
        offset = candidate_start - obstacle_start
        projection_start = float(
            (offset @ obstacle_direction) / obstacle_length_squared
        )
        projection_rate = float(
            (direction @ obstacle_direction) / obstacle_length_squared
        )
        projection_tolerance = 128.0 * np.finfo(np.float64).eps
        if abs(projection_rate) <= projection_tolerance:
            projection_interval = (
                (0.0, 1.0)
                if -projection_tolerance
                <= projection_start
                <= 1.0 + projection_tolerance
                else None
            )
        else:
            first_crossing = -projection_start / projection_rate
            second_crossing = (1.0 - projection_start) / projection_rate
            lo = max(0.0, min(first_crossing, second_crossing))
            hi = min(1.0, max(first_crossing, second_crossing))
            projection_interval = (
                (lo, hi) if lo <= hi + projection_tolerance else None
            )
        if projection_interval is not None:
            perpendicular_offset = offset - projection_start * obstacle_direction
            perpendicular_direction = direction - projection_rate * obstacle_direction
            radial_interval = _quadratic_sublevel_interval(
                perpendicular_offset,
                perpendicular_direction,
                clearance_cm,
            )
            if radial_interval is not None:
                lo = max(projection_interval[0], radial_interval[0])
                hi = min(projection_interval[1], radial_interval[1])
                if lo <= hi + projection_tolerance:
                    intervals.append((lo, hi))

    if not intervals:
        return None
    return (
        min(interval[0] for interval in intervals),
        max(interval[1] for interval in intervals),
    )


def _generated_compact_initial_exit_permissions(geometry, relative_tolerance):
    """Resolve exact local-lumen permissions for each generated CSV edge."""
    starts = geometry["starts_cm"]
    ends = geometry["ends_cm"]
    radii = geometry["radii_cm"]
    segment_ids = geometry["segment_ids"]
    parent_ids = geometry["parent_ids"]
    chunk_ids = geometry["chunk_ids"]
    compact_starts = geometry["compact_starts_cm"]
    compact_ends = geometry["compact_ends_cm"]
    compact_radii = geometry["compact_radii_cm"]
    compact_segment_ids = geometry["compact_segment_ids"]
    compact_logical_ids = geometry["compact_logical_ids"]
    all_parent_ids = geometry["all_parent_ids"]
    all_generated = geometry["all_generated"]

    compact_index_by_id = {
        int(segment_id): index
        for index, segment_id in enumerate(compact_segment_ids)
    }
    generated_index_by_id = {
        int(segment_id): index
        for index, segment_id in enumerate(segment_ids)
    }
    logical_physical_indices = {}
    for compact, logical_id in enumerate(compact_logical_ids):
        logical_physical_indices.setdefault(int(logical_id), []).append(compact)

    chunk_ancestor_cache = {}

    def chunk_ancestors(chunk_id):
        cached = chunk_ancestor_cache.get(chunk_id)
        if cached is not None:
            return cached
        ancestors = []
        seen_logical = set()
        current = int(chunk_id)
        while current > 0:
            if all_generated[current - 1]:
                raise ValueError(
                    f"chunk {chunk_id} has generated row {current} in its compact ancestry"
                )
            compact_index = compact_index_by_id.get(current)
            if compact_index is None:
                raise ValueError(f"compact ancestor {current} has no compact geometry")
            logical = int(compact_logical_ids[compact_index])
            if logical not in seen_logical:
                seen_logical.add(logical)
                ancestors.append(logical)
            current = int(all_parent_ids[current - 1])
        result = tuple(ancestors)
        chunk_ancestor_cache[chunk_id] = result
        return result

    parameter_tolerance = max(
        relative_tolerance, 128.0 * np.finfo(np.float64).eps
    )
    initial_exit_active = np.zeros(len(segment_ids), dtype=bool)
    local_permissions = {}
    generated_children = np.zeros(len(segment_ids), dtype=np.int32)
    for parent_id in parent_ids:
        parent_index = generated_index_by_id.get(int(parent_id))
        if parent_index is not None:
            generated_children[parent_index] += 1

    for generated in range(len(segment_ids)):
        parent_id = int(parent_ids[generated])
        parent_generated = generated_index_by_id.get(parent_id)
        parent_active = (
            True if parent_generated is None else bool(initial_exit_active[parent_generated])
        )
        if not parent_active:
            continue

        chunk_id = int(chunk_ids[generated])
        chunk_compact = compact_index_by_id.get(chunk_id)
        if chunk_compact is None:
            raise ValueError(f"chunk {chunk_id} has no compact geometry")
        chunk_origin = compact_ends[chunk_compact]
        candidate_radius = radii[generated]
        intervals = []
        for logical in chunk_ancestors(chunk_id):
            physical_indices = logical_physical_indices[logical]
            clearance_cm = candidate_radius + compact_radii[physical_indices[0]]
            if min(
                _point_segment_distance(
                    chunk_origin, compact_starts[compact], compact_ends[compact]
                )
                for compact in physical_indices
            ) >= clearance_cm * (1.0 - relative_tolerance):
                continue
            for compact in physical_indices:
                interval = _segment_capsule_parameter_interval(
                    starts[generated],
                    ends[generated],
                    compact_starts[compact],
                    compact_ends[compact],
                    clearance_cm * (1.0 - relative_tolerance),
                )
                if interval is not None:
                    intervals.append((interval[0], interval[1], compact))

        intervals.sort(key=lambda item: item[0])
        allowed_until = 0.0
        for interval_start, interval_end, _ in intervals:
            if interval_start > allowed_until + parameter_tolerance:
                break
            allowed_until = max(allowed_until, interval_end)
        allowed = frozenset(
            compact
            for interval_start, _, compact in intervals
            if interval_start <= allowed_until + parameter_tolerance
        )
        if allowed:
            local_permissions[generated] = allowed
        initial_exit_active[generated] = allowed_until >= (
            1.0 - parameter_tolerance
        )

    unresolved = np.flatnonzero(initial_exit_active & (generated_children == 0))
    return local_permissions, unresolved


def _reach_bin_keys(reaches_cm):
    tiny = np.finfo(np.float64).tiny
    return np.ceil(np.log2(np.maximum(reaches_cm, tiny))).astype(np.int32)


def audit_cross_chunk_clearance(
    csv_path: str,
    *,
    workers: int = 1,
    batch_size: int = 10_000,
    relative_tolerance: float = 1.0e-9,
    max_examples: int = 20,
):
    geometry = load_generated_segments(csv_path)
    starts = geometry["starts_cm"]
    ends = geometry["ends_cm"]
    radii = geometry["radii_cm"]
    segment_ids = geometry["segment_ids"]
    parent_ids = geometry["parent_ids"]
    chunk_ids = geometry["chunk_ids"]
    compact_starts = geometry["compact_starts_cm"]
    compact_ends = geometry["compact_ends_cm"]
    compact_radii = geometry["compact_radii_cm"]
    compact_segment_ids = geometry["compact_segment_ids"]
    generated_count = len(radii)
    if generated_count == 0:
        raise ValueError("arterial CSV contains no subdivided segments")

    midpoints = 0.5 * (starts + ends)
    reaches = 0.5 * np.linalg.norm(ends - starts, axis=1) + radii
    keys = _reach_bin_keys(reaches)
    groups = {
        int(key): np.flatnonzero(keys == key)
        for key in np.unique(keys)
    }
    trees = {
        key: cKDTree(midpoints[indices])
        for key, indices in groups.items()
    }

    broadphase_pairs = 0
    exact_pairs = 0
    same_chunk_pairs = 0
    violations = 0
    minimum_surface_clearance_cm = math.inf
    minimum_ratio = math.inf
    examples = []
    ordered_keys = sorted(groups)
    for first_position, first_key in enumerate(ordered_keys):
        first_indices = groups[first_key]
        first_upper = 2.0**first_key
        for second_key in ordered_keys[first_position:]:
            second_indices = groups[second_key]
            second_upper = 2.0**second_key
            second_tree = trees[second_key]
            query_radius = first_upper + second_upper
            same_bin = first_key == second_key
            for lo in range(0, len(first_indices), batch_size):
                block_indices = first_indices[lo : lo + batch_size]
                neighborhoods = second_tree.query_ball_point(
                    midpoints[block_indices], query_radius, workers=workers
                )
                for local_first, local_neighbors in enumerate(neighborhoods):
                    first = int(block_indices[local_first])
                    for second_local in local_neighbors:
                        second = int(second_indices[second_local])
                        if same_bin and second <= first:
                            continue
                        broadphase_pairs += 1
                        if chunk_ids[first] == chunk_ids[second]:
                            same_chunk_pairs += 1
                            continue
                        midpoint_distance = float(
                            np.linalg.norm(midpoints[first] - midpoints[second])
                        )
                        if midpoint_distance > reaches[first] + reaches[second]:
                            continue
                        exact_pairs += 1
                        centerline_distance = segment_segment_distance(
                            starts[first], ends[first], starts[second], ends[second]
                        )
                        radius_sum = radii[first] + radii[second]
                        surface_clearance = centerline_distance - radius_sum
                        ratio = centerline_distance / radius_sum
                        minimum_surface_clearance_cm = min(
                            minimum_surface_clearance_cm, surface_clearance
                        )
                        minimum_ratio = min(minimum_ratio, ratio)
                        if centerline_distance >= radius_sum * (
                            1.0 - relative_tolerance
                        ):
                            continue
                        violations += 1
                        if len(examples) < max_examples:
                            examples.append(
                                {
                                    "first_segment_id": int(segment_ids[first]),
                                    "second_segment_id": int(segment_ids[second]),
                                    "first_chunk_id": int(chunk_ids[first]),
                                    "second_chunk_id": int(chunk_ids[second]),
                                    "centerline_distance_um": 1.0e4
                                    * centerline_distance,
                                    "radius_sum_um": 1.0e4 * radius_sum,
                                    "surface_clearance_um": 1.0e4
                                    * surface_clearance,
                                }
                            )

    compact_midpoints = 0.5 * (compact_starts + compact_ends)
    compact_reaches = (
        0.5 * np.linalg.norm(compact_ends - compact_starts, axis=1)
        + compact_radii
    )
    compact_keys_array = _reach_bin_keys(compact_reaches)
    compact_groups = {
        int(key): np.flatnonzero(compact_keys_array == key)
        for key in np.unique(compact_keys_array)
    }
    compact_trees = {
        key: cKDTree(compact_midpoints[indices])
        for key, indices in compact_groups.items()
    }
    generated_compact_broadphase_pairs = 0
    generated_compact_direct_parents_skipped = 0
    generated_compact_topological_neighborhoods_skipped = 0
    generated_compact_exact_pairs = 0
    generated_compact_violations = 0
    minimum_generated_compact_surface_clearance_cm = math.inf
    minimum_generated_compact_ratio = math.inf
    generated_compact_examples = []
    local_exit_permissions, unresolved_leaf_exits = (
        _generated_compact_initial_exit_permissions(geometry, relative_tolerance)
    )

    for generated_key in ordered_keys:
        generated_indices = groups[generated_key]
        generated_upper = 2.0**generated_key
        for compact_key in sorted(compact_groups):
            compact_indices = compact_groups[compact_key]
            compact_upper = 2.0**compact_key
            compact_tree = compact_trees[compact_key]
            query_radius = generated_upper + compact_upper
            for lo in range(0, len(generated_indices), batch_size):
                block_indices = generated_indices[lo : lo + batch_size]
                neighborhoods = compact_tree.query_ball_point(
                    midpoints[block_indices], query_radius, workers=workers
                )
                for local_generated, local_neighbors in enumerate(neighborhoods):
                    generated = int(block_indices[local_generated])
                    for compact_local in local_neighbors:
                        compact = int(compact_indices[compact_local])
                        generated_compact_broadphase_pairs += 1
                        midpoint_distance = float(
                            np.linalg.norm(
                                midpoints[generated] - compact_midpoints[compact]
                            )
                        )
                        if midpoint_distance > (
                            reaches[generated] + compact_reaches[compact]
                        ):
                            continue
                        generated_compact_exact_pairs += 1
                        centerline_distance = segment_segment_distance(
                            starts[generated],
                            ends[generated],
                            compact_starts[compact],
                            compact_ends[compact],
                        )
                        radius_sum = radii[generated] + compact_radii[compact]
                        surface_clearance = centerline_distance - radius_sum
                        ratio = centerline_distance / radius_sum
                        if centerline_distance >= radius_sum * (
                            1.0 - relative_tolerance
                        ):
                            continue
                        generated_parent_id = int(parent_ids[generated])
                        if compact in local_exit_permissions.get(
                            generated, frozenset()
                        ):
                            generated_compact_topological_neighborhoods_skipped += 1
                            if generated_parent_id == int(compact_segment_ids[compact]):
                                generated_compact_direct_parents_skipped += 1
                            continue
                        minimum_generated_compact_surface_clearance_cm = min(
                            minimum_generated_compact_surface_clearance_cm,
                            surface_clearance,
                        )
                        minimum_generated_compact_ratio = min(
                            minimum_generated_compact_ratio, ratio
                        )
                        generated_compact_violations += 1
                        if len(generated_compact_examples) < max_examples:
                            generated_compact_examples.append(
                                {
                                    "generated_segment_id": int(
                                        segment_ids[generated]
                                    ),
                                    "compact_segment_id": int(
                                        compact_segment_ids[compact]
                                    ),
                                    "generated_parent_id": int(
                                        parent_ids[generated]
                                    ),
                                    "generated_chunk_id": int(
                                        chunk_ids[generated]
                                    ),
                                    "centerline_distance_um": 1.0e4
                                    * centerline_distance,
                                    "radius_sum_um": 1.0e4 * radius_sum,
                                    "surface_clearance_um": 1.0e4
                                    * surface_clearance,
                                }
                            )

    return {
        "arterial_csv": os.path.abspath(csv_path),
        "segment_rows": geometry["total_rows"],
        "generated_segment_rows": generated_count,
        "compact_segment_rows": int(len(compact_radii)),
        "compact_logical_mapping_source": geometry[
            "compact_logical_mapping_source"
        ],
        "generated_chunks": int(len(np.unique(chunk_ids))),
        "reach_bins": {
            str(key): {
                "rows": int(len(groups[key])),
                "upper_reach_mm": 10.0 * 2.0**key,
            }
            for key in ordered_keys
        },
        "broadphase_pairs": broadphase_pairs,
        "same_chunk_pairs_skipped": same_chunk_pairs,
        "cross_chunk_pairs_exactly_evaluated": exact_pairs,
        "cross_chunk_capsule_clearance_violations": violations,
        "minimum_cross_chunk_surface_clearance_um": (
            None
            if not math.isfinite(minimum_surface_clearance_cm)
            else 1.0e4 * minimum_surface_clearance_cm
        ),
        "minimum_centerline_to_radius_sum_ratio": (
            None if not math.isfinite(minimum_ratio) else minimum_ratio
        ),
        "relative_tolerance": relative_tolerance,
        "generated_to_compact_broadphase_pairs": generated_compact_broadphase_pairs,
        "generated_to_compact_direct_parents_skipped": generated_compact_direct_parents_skipped,
        "generated_to_compact_local_topology_overlaps_skipped": generated_compact_topological_neighborhoods_skipped,
        "generated_to_compact_pairs_exactly_evaluated": generated_compact_exact_pairs,
        "generated_to_compact_capsule_clearance_violations": generated_compact_violations,
        "generated_terminal_leaves_inside_compact_lumen": int(
            len(unresolved_leaf_exits)
        ),
        "generated_terminal_leaves_inside_compact_lumen_examples": [
            int(segment_ids[index]) for index in unresolved_leaf_exits[:max_examples]
        ],
        "minimum_generated_to_compact_surface_clearance_um": (
            None
            if not math.isfinite(minimum_generated_compact_surface_clearance_cm)
            else 1.0e4 * minimum_generated_compact_surface_clearance_cm
        ),
        "minimum_generated_to_compact_centerline_to_radius_sum_ratio": (
            None
            if not math.isfinite(minimum_generated_compact_ratio)
            else minimum_generated_compact_ratio
        ),
        "accepted": violations == 0
        and generated_compact_violations == 0
        and len(unresolved_leaf_exits) == 0,
        "violation_examples": examples,
        "generated_to_compact_violation_examples": generated_compact_examples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arterial_csv")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--relative-tolerance", type=float, default=1.0e-9)
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument("--output-json")
    parser.add_argument("--allow-violations", action="store_true")
    args = parser.parse_args(argv)
    if args.workers == 0:
        parser.error("--workers must be nonzero")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if not 0.0 <= args.relative_tolerance < 1.0:
        parser.error("--relative-tolerance must be in [0,1)")
    if args.max_examples < 0:
        parser.error("--max-examples must be nonnegative")

    result = audit_cross_chunk_clearance(
        args.arterial_csv,
        workers=args.workers,
        batch_size=args.batch_size,
        relative_tolerance=args.relative_tolerance,
        max_examples=args.max_examples,
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.write("\n")
        print(f"[cross-chunk-audit] wrote {args.output_json}", flush=True)
    if not result["accepted"]:
        if args.allow_violations:
            print("[cross-chunk-audit] FAIL (allowed for analysis)", flush=True)
            return 0
        print("[cross-chunk-audit] FAIL", flush=True)
        return 2
    print("[cross-chunk-audit] PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
