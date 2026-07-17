#!/usr/bin/env python3
"""Independently audit compact arterial topology and finite-radius clearance.

The compact tree consists of every non-``subdivided`` arterial CSV row. For
each spatially possible capsule pair, this audit computes exact segment-to-
segment distance. Overlap is exempt only inside a geometrically resolved,
topologically connected junction neighborhood. Parallel duplicate siblings,
parent retracing, and nonlocal crossings remain violations.

Supplied XCAT-to-XCAT findings are reported but not silently altered. The
acceptance gate applies to simulator-predicted (``grown``) geometry and to the
single-root requirement.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from scipy.spatial import cKDTree

from audit_cross_chunk_clearance import (
    _reach_bin_keys,
    load_generated_segments,
    segment_segment_distance,
)


class _CompactTreeMetric:
    def __init__(self, parent_ids, end_depth_cm):
        count = len(parent_ids)
        expected = np.arange(1, count + 1, dtype=np.int64)
        if np.any(parent_ids < 0) or np.any(parent_ids >= expected):
            raise ValueError("compact parent ids are not topologically ordered")
        self.parents = np.zeros(count + 1, dtype=np.int64)
        self.parents[1:] = parent_ids
        self.depth_cm = np.zeros(count + 1, dtype=np.float64)
        self.depth_cm[1:] = end_depth_cm
        self.level = np.zeros(count + 1, dtype=np.int32)
        for vertex in range(1, count + 1):
            self.level[vertex] = self.level[self.parents[vertex]] + 1
        self.up = [self.parents.copy()]
        while (1 << len(self.up)) <= int(self.level.max(initial=0)):
            previous = self.up[-1]
            self.up.append(previous[previous])

    def lca(self, first: int, second: int) -> int:
        if self.level[first] < self.level[second]:
            first, second = second, first
        difference = int(self.level[first] - self.level[second])
        bit = 0
        while difference:
            if difference & 1:
                first = int(self.up[bit][first])
            difference >>= 1
            bit += 1
        if first == second:
            return first
        for bit in range(len(self.up) - 1, -1, -1):
            first_up = int(self.up[bit][first])
            second_up = int(self.up[bit][second])
            if first_up != second_up:
                first = first_up
                second = second_up
        return int(self.parents[first])

    def distance_cm(self, first: int, second: int) -> float:
        ancestor = self.lca(first, second)
        return float(
            self.depth_cm[first]
            + self.depth_cm[second]
            - 2.0 * self.depth_cm[ancestor]
        )


def _direct_junction_is_resolved(
    candidate_start,
    candidate_end,
    obstacle_far,
    clearance_cm,
    relative_tolerance,
):
    candidate_vector = candidate_end - candidate_start
    obstacle_vector = obstacle_far - candidate_start
    candidate_length = float(np.linalg.norm(candidate_vector))
    obstacle_length = float(np.linalg.norm(obstacle_vector))
    if candidate_length <= 0.0 or obstacle_length <= 0.0:
        return False
    candidate_direction = candidate_vector / candidate_length
    obstacle_direction = obstacle_vector / obstacle_length
    cosine = float(np.clip(candidate_direction @ obstacle_direction, -1.0, 1.0))
    sine_half_angle = math.sqrt(max(0.0, 0.5 * (1.0 - cosine)))
    if sine_half_angle <= 64.0 * np.finfo(np.float64).eps:
        return False
    separation_length = clearance_cm / (2.0 * sine_half_angle)
    if candidate_length < separation_length * (1.0 - relative_tolerance):
        return False
    if obstacle_length < separation_length * (1.0 - relative_tolerance):
        return True
    checked_candidate_start = (
        candidate_start + separation_length * candidate_direction
    )
    checked_obstacle_start = candidate_start + separation_length * obstacle_direction
    return segment_segment_distance(
        checked_candidate_start,
        candidate_end,
        checked_obstacle_start,
        obstacle_far,
    ) >= clearance_cm * (1.0 - relative_tolerance)


def _point_segment_distance(point, start, stop):
    direction = stop - start
    length_squared = float(direction @ direction)
    if length_squared <= 0.0:
        return float(np.linalg.norm(point - start))
    parameter = float(np.clip(((point - start) @ direction) / length_squared, 0.0, 1.0))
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
            perpendicular_offset = (
                offset - projection_start * obstacle_direction
            )
            perpendicular_direction = (
                direction - projection_rate * obstacle_direction
            )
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


def _committed_xcat_exit_local_obstacles(
    grown,
    starts,
    ends,
    radii,
    parent_ids,
    predicted,
    fixed_indices,
    has_compact_children,
    relative_tolerance,
):
    """Return fixed capsules in the grown edge's connected initial exit."""
    if not bool(predicted[grown]):
        return frozenset()

    chain = [grown]
    parent_id = int(parent_ids[grown])
    while parent_id > 0 and bool(predicted[parent_id - 1]):
        chain.append(parent_id - 1)
        parent_id = int(parent_ids[parent_id - 1])
    if parent_id <= 0 or bool(predicted[parent_id - 1]):
        return frozenset()
    chain.reverse()

    parameter_tolerance = max(
        relative_tolerance, 128.0 * np.finfo(np.float64).eps
    )
    for segment in chain:
        intervals = []
        for obstacle in fixed_indices:
            clearance_cm = (radii[segment] + radii[obstacle]) * (
                1.0 - relative_tolerance
            )
            interval = _segment_capsule_parameter_interval(
                starts[segment],
                ends[segment],
                starts[obstacle],
                ends[obstacle],
                clearance_cm,
            )
            if interval is not None:
                intervals.append((interval[0], interval[1], int(obstacle)))
        intervals.sort(key=lambda item: item[0])
        allowed_until = 0.0
        for interval_start, interval_end, _ in intervals:
            if interval_start > allowed_until + parameter_tolerance:
                break
            allowed_until = max(allowed_until, interval_end)
        if segment == grown:
            if not bool(has_compact_children[grown + 1]) and allowed_until >= (
                1.0 - parameter_tolerance
            ):
                return frozenset()
            return frozenset(
                obstacle
                for interval_start, _, obstacle in intervals
                if interval_start <= allowed_until + parameter_tolerance
            )
        if allowed_until < 1.0 - parameter_tolerance:
            return frozenset()
    return frozenset()


def _overlap_is_local(
    earlier,
    candidate,
    starts,
    ends,
    segment_ids,
    parent_ids,
    radii,
    predicted,
    fixed_indices,
    xcat_exit_cache,
    has_compact_children,
    metric,
    clearance_cm,
    relative_tolerance,
):
    earlier_id = int(segment_ids[earlier])
    candidate_id = int(segment_ids[candidate])
    if bool(predicted[earlier]) != bool(predicted[candidate]):
        grown = earlier if bool(predicted[earlier]) else candidate
        fixed = candidate if grown == earlier else earlier
        local_fixed = xcat_exit_cache.get(grown)
        if local_fixed is None:
            local_fixed = _committed_xcat_exit_local_obstacles(
                grown,
                starts,
                ends,
                radii,
                parent_ids,
                predicted,
                fixed_indices,
                has_compact_children,
                relative_tolerance,
            )
            xcat_exit_cache[grown] = local_fixed
        if fixed in local_fixed:
            return "xcat_exit"

    attachment = int(parent_ids[candidate_id - 1])
    earlier_parent = int(parent_ids[earlier_id - 1])

    obstacle_far = None
    if earlier_id == attachment:
        obstacle_far = starts[earlier]
    elif earlier_parent == attachment:
        obstacle_far = ends[earlier]
        earlier_is_terminal = not bool(has_compact_children[earlier_id])
        candidate_is_terminal = not bool(has_compact_children[candidate_id])
        threshold = clearance_cm * (1.0 - relative_tolerance)
        if candidate_is_terminal and _point_segment_distance(
            ends[candidate], starts[earlier], ends[earlier]
        ) < threshold:
            return None
        if earlier_is_terminal and _point_segment_distance(
            ends[earlier], starts[candidate], ends[candidate]
        ) < threshold:
            return None
    if obstacle_far is not None:
        if _direct_junction_is_resolved(
            starts[candidate],
            ends[candidate],
            obstacle_far,
            clearance_cm,
            relative_tolerance,
        ):
            return "junction"

    gap_cm = min(
        metric.distance_cm(attachment, earlier_parent),
        metric.distance_cm(attachment, earlier_id),
    )
    local_allowance_cm = max(clearance_cm - gap_cm, 0.0)
    candidate_vector = ends[candidate] - starts[candidate]
    candidate_length_cm = float(np.linalg.norm(candidate_vector))
    if local_allowance_cm >= candidate_length_cm * (1.0 - relative_tolerance):
        return "junction"
    checked_start = starts[candidate]
    if local_allowance_cm > 0.0:
        checked_start = (
            starts[candidate]
            + (local_allowance_cm / candidate_length_cm) * candidate_vector
        )
    return "junction" if segment_segment_distance(
        checked_start,
        ends[candidate],
        starts[earlier],
        ends[earlier],
    ) >= clearance_cm * (1.0 - relative_tolerance) else None


def audit_compact_tree_clearance(
    csv_path: str,
    *,
    workers: int = 1,
    batch_size: int = 10_000,
    relative_tolerance: float = 1.0e-9,
    max_examples: int = 20,
):
    geometry = load_generated_segments(csv_path)
    starts = geometry["compact_starts_cm"]
    ends = geometry["compact_ends_cm"]
    radii = geometry["compact_radii_cm"]
    segment_ids = geometry["compact_segment_ids"]
    predicted = geometry["compact_predicted"]
    fixed_indices = np.flatnonzero(~predicted)
    compact_count = len(segment_ids)
    expected_ids = np.arange(1, compact_count + 1, dtype=np.int64)
    if not np.array_equal(segment_ids, expected_ids):
        raise ValueError(
            "compact rows must precede subdivided rows and have contiguous ids"
        )
    parent_ids = geometry["all_parent_ids"][:compact_count]
    compact_child_counts = np.bincount(
        parent_ids[parent_ids > 0], minlength=compact_count + 1
    )
    has_compact_children = compact_child_counts > 0
    end_depth_cm = geometry["all_depth_end_cm"][:compact_count]
    root_segments = int(np.count_nonzero(parent_ids == 0))
    metric = _CompactTreeMetric(parent_ids, end_depth_cm)

    lengths = np.linalg.norm(ends - starts, axis=1)
    degenerate = lengths <= 1.0e-6
    predicted_degenerate = int(np.count_nonzero(degenerate & predicted))
    fixed_degenerate = int(np.count_nonzero(degenerate & ~predicted))

    duplicate_groups = {}
    for index in range(compact_count):
        key = (
            int(parent_ids[index]),
            starts[index].tobytes(),
            ends[index].tobytes(),
        )
        duplicate_groups.setdefault(key, []).append(index)
    duplicate_pairs = 0
    predicted_duplicate_pairs = 0
    duplicate_examples = []
    for indices in duplicate_groups.values():
        if len(indices) < 2:
            continue
        for first_position, first in enumerate(indices[:-1]):
            for second in indices[first_position + 1 :]:
                duplicate_pairs += 1
                involves_prediction = bool(predicted[first] or predicted[second])
                predicted_duplicate_pairs += int(involves_prediction)
                if len(duplicate_examples) < max_examples:
                    duplicate_examples.append(
                        {
                            "first_segment_id": int(segment_ids[first]),
                            "second_segment_id": int(segment_ids[second]),
                            "involves_prediction": involves_prediction,
                        }
                    )

    midpoints = 0.5 * (starts + ends)
    reaches = 0.5 * lengths + radii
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
    capsule_overlap_pairs = 0
    local_junction_overlaps = 0
    committed_xcat_exit_overlaps = 0
    xcat_exit_cache = {}
    violations = 0
    predicted_violations = 0
    fixed_only_violations = 0
    minimum_violation_surface_clearance_cm = math.inf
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
                        if float(np.linalg.norm(midpoints[first] - midpoints[second])) > (
                            reaches[first] + reaches[second]
                        ):
                            continue
                        exact_pairs += 1
                        centerline_distance_cm = segment_segment_distance(
                            starts[first], ends[first], starts[second], ends[second]
                        )
                        clearance_cm = radii[first] + radii[second]
                        if centerline_distance_cm >= clearance_cm * (
                            1.0 - relative_tolerance
                        ):
                            continue
                        capsule_overlap_pairs += 1
                        earlier, candidate = (
                            (first, second)
                            if segment_ids[first] < segment_ids[second]
                            else (second, first)
                        )
                        local_overlap = _overlap_is_local(
                            earlier,
                            candidate,
                            starts,
                            ends,
                            segment_ids,
                            parent_ids,
                            radii,
                            predicted,
                            fixed_indices,
                            xcat_exit_cache,
                            has_compact_children,
                            metric,
                            clearance_cm,
                            relative_tolerance,
                        )
                        if local_overlap is not None:
                            local_junction_overlaps += 1
                            committed_xcat_exit_overlaps += int(
                                local_overlap == "xcat_exit"
                            )
                            continue
                        violations += 1
                        involves_prediction = bool(
                            predicted[first] or predicted[second]
                        )
                        predicted_violations += int(involves_prediction)
                        fixed_only_violations += int(not involves_prediction)
                        surface_clearance_cm = (
                            centerline_distance_cm - clearance_cm
                        )
                        minimum_violation_surface_clearance_cm = min(
                            minimum_violation_surface_clearance_cm,
                            surface_clearance_cm,
                        )
                        if len(examples) < max_examples:
                            examples.append(
                                {
                                    "first_segment_id": int(segment_ids[first]),
                                    "second_segment_id": int(segment_ids[second]),
                                    "involves_prediction": involves_prediction,
                                    "centerline_distance_um": 1.0e4
                                    * centerline_distance_cm,
                                    "radius_sum_um": 1.0e4 * clearance_cm,
                                    "surface_clearance_um": 1.0e4
                                    * surface_clearance_cm,
                                }
                            )

    accepted = (
        root_segments == 1
        and predicted_degenerate == 0
        and predicted_duplicate_pairs == 0
        and predicted_violations == 0
    )
    return {
        "arterial_csv": os.path.abspath(csv_path),
        "compact_segment_rows": compact_count,
        "predicted_compact_segment_rows": int(np.count_nonzero(predicted)),
        "fixed_compact_segment_rows": int(np.count_nonzero(~predicted)),
        "root_segments": root_segments,
        "single_root": root_segments == 1,
        "predicted_degenerate_segments": predicted_degenerate,
        "fixed_input_degenerate_segments": fixed_degenerate,
        "duplicate_geometric_child_pairs": duplicate_pairs,
        "predicted_duplicate_geometric_child_pairs": predicted_duplicate_pairs,
        "broadphase_pairs": broadphase_pairs,
        "pairs_exactly_evaluated": exact_pairs,
        "capsule_overlap_pairs": capsule_overlap_pairs,
        "local_junction_overlaps_exempted": local_junction_overlaps,
        "committed_xcat_exit_overlaps_exempted": committed_xcat_exit_overlaps,
        "capsule_clearance_violations": violations,
        "predicted_capsule_clearance_violations": predicted_violations,
        "fixed_input_only_capsule_clearance_findings": fixed_only_violations,
        "minimum_violation_surface_clearance_um": (
            None
            if not math.isfinite(minimum_violation_surface_clearance_cm)
            else 1.0e4 * minimum_violation_surface_clearance_cm
        ),
        "relative_tolerance": relative_tolerance,
        "accepted": accepted,
        "duplicate_examples": duplicate_examples,
        "violation_examples": examples,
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

    result = audit_compact_tree_clearance(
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
        print(f"[compact-clearance-audit] wrote {args.output_json}", flush=True)
    if not result["accepted"]:
        if args.allow_violations:
            print(
                "[compact-clearance-audit] FAIL (allowed for analysis)",
                flush=True,
            )
            return 0
        print("[compact-clearance-audit] FAIL", flush=True)
        return 2
    print("[compact-clearance-audit] PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
