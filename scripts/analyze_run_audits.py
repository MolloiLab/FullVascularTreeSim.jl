#!/usr/bin/env python3
"""Summarize large VascularTreeSim run audits.

The script intentionally uses only the Python standard library so it can be
copied to the SSH machine and run beside heavy output directories.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from array import array
from collections import Counter


PAIR_RE = re.compile(r"([^=\s]+)=([^\s]+)")


def parse_pairs(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in PAIR_RE.findall(text or ""):
        try:
            out[key] = float(value)
        except ValueError:
            pass
    return out


def q(sorted_values: array, p: float) -> float:
    n = len(sorted_values)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(sorted_values[0])
    pos = (n - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def quantiles(values: array, ps: tuple[float, ...] = (0.5, 0.9, 0.95, 0.99, 1.0)) -> dict[str, float]:
    values = array(values.typecode, values)
    values = array(values.typecode, sorted(values))
    return {f"q{int(p * 100):02d}": q(values, p) for p in ps}


def as_float(row: dict[str, str], key: str) -> float:
    text = row.get(key, "")
    if text == "" or text.lower() == "nan":
        return float("nan")
    return float(text)


def as_int(row: dict[str, str], key: str) -> int:
    text = row.get(key, "")
    if text == "":
        return 0
    return int(float(text))


def summarize_progress(base: str) -> None:
    path = os.path.join(base, "growth_progress.csv")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("progress: no rows")
        return

    final = rows[-1]
    p95_values = [as_float(r, "global_p95_cm") for r in rows]
    added_values = [as_int(r, "total_added") for r in rows]
    target_cm = 0.145503
    first_cross = next(
        ((as_int(r, "round"), as_int(r, "total_added"), as_float(r, "global_p95_cm"))
         for r in rows if as_float(r, "global_p95_cm") <= target_cm),
        None,
    )
    print("PROGRESS")
    print(f"  logged_rounds={len(rows)} final_logged_round={as_int(final, 'round')}")
    print(f"  final_added={as_int(final, 'total_added')} final_p95_mm={as_float(final, 'global_p95_cm') * 10:.6g} final_max_mm={as_float(final, 'global_max_cm') * 10:.6g}")
    print(f"  final_branch_cap_total={as_int(final, 'branch_cap_total')} final_unfilled_cap={as_int(final, 'branch_cap_unfilled')}")
    if first_cross:
        rnd, added, p95 = first_cross
        print(f"  first_p95_below_equal_volume_radius_round={rnd} added={added} p95_mm={p95 * 10:.6g}")
    print(f"  logged_p95_mm_start={p95_values[0] * 10:.6g} end={p95_values[-1] * 10:.6g}")
    print(f"  logged_added_start={added_values[0]} end={added_values[-1]}")

    per_added = parse_pairs(final.get("per_tree_added", ""))
    territory = parse_pairs(final.get("territory_counts", ""))
    top_added = sorted(per_added.items(), key=lambda kv: kv[1], reverse=True)[:8]
    top_terr = sorted(territory.items(), key=lambda kv: kv[1], reverse=True)[:8]
    print("  top_added=" + " ".join(f"{k}:{int(v)}" for k, v in top_added))
    print("  top_territory=" + " ".join(f"{k}:{int(v)}" for k, v in top_terr))


def summarize_seed_territory(base: str, prefix: str) -> None:
    path = os.path.join(base, f"{prefix}_seed_territory_audit.csv")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    total_final = sum(as_int(r, "final_territory_points") for r in rows)
    total_added = sum(as_int(r, "added") for r in rows)
    total_initial = sum(as_int(r, "initial_territory_points") for r in rows)
    rows_sorted = sorted(rows, key=lambda r: as_int(r, "final_territory_points"), reverse=True)
    print("SEED_TERRITORY")
    print(f"  seeds={len(rows)} total_initial_points={total_initial} total_final_points={total_final} total_added={total_added}")
    print("  top_final_territories:")
    for r in rows_sorted[:10]:
        name = r["seed_name"].replace("XCATRightLegCorrected50um_", "")
        final_frac = as_float(r, "final_territory_fraction")
        init_frac = as_float(r, "initial_territory_fraction")
        cap_frac = as_float(r, "branch_cap_fraction")
        print(
            f"    {name}: final={final_frac:.6f} initial={init_frac:.6f} cap={cap_frac:.6f} "
            f"added={as_int(r, 'added')} p95_mm={as_float(r, 'p95_mm'):.6g} "
            f"path_mm={as_float(r, 'path_length_mm'):.3f} root_mm={as_float(r, 'proximal_diameter_mm'):.3f}"
        )
    print("  bottom_final_territories:")
    for r in rows_sorted[-6:]:
        name = r["seed_name"].replace("XCATRightLegCorrected50um_", "")
        print(
            f"    {name}: final={as_float(r, 'final_territory_fraction'):.6f} "
            f"initial={as_float(r, 'initial_territory_fraction'):.6f} cap={as_float(r, 'branch_cap_fraction'):.6f} "
            f"added={as_int(r, 'added')} p95_mm={as_float(r, 'p95_mm'):.6g}"
        )


def summarize_terminal_paths(base: str, prefix: str) -> None:
    path = os.path.join(base, f"{prefix}_20um_terminal_path_audit.csv")
    length = array("d")
    resistance = array("d")
    generation = array("d")
    branch_generation = array("d")
    min_diam = array("d")
    degree2 = array("d")
    count_by_role: Counter[str] = Counter()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            role = row.get("role", "")
            count_by_role[role] += 1
            if role != "grown_artery":
                continue
            length.append(as_float(row, "path_length_mm"))
            resistance.append(as_float(row, "path_resistance_abs"))
            generation.append(as_float(row, "generation"))
            branch_generation.append(as_float(row, "branchpoint_generation"))
            min_diam.append(as_float(row, "min_path_diameter_um"))
            degree2.append(as_float(row, "degree2_segment_count"))

    print("TERMINAL_PATHS")
    print("  roles=" + " ".join(f"{k}:{v}" for k, v in sorted(count_by_role.items())))
    for label, values, units in (
        ("grown_path_length", length, "mm"),
        ("grown_path_resistance", resistance, "abs"),
        ("grown_generation", generation, ""),
        ("grown_branchpoint_generation", branch_generation, ""),
        ("grown_min_path_diameter", min_diam, "um"),
        ("grown_degree2_segments", degree2, ""),
    ):
        qs = quantiles(values)
        print("  " + label + "=" + " ".join(f"{k}:{v:.6g}{units}" for k, v in qs.items()))


def summarize_topology(base: str, prefix: str) -> None:
    path = os.path.join(base, f"{prefix}_20um_topology_audit.csv")
    length = array("d")
    diameter = array("d")
    ld = array("d")
    path_length = array("d")
    generation = array("d")
    branch_generation = array("d")
    subtree_terms = array("d")
    roles: Counter[str] = Counter()
    orphan = 0
    max_ld = (-1.0, "")
    max_path = (-1.0, "")
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            role = row.get("role", "")
            roles[role] += 1
            if row.get("orphan_grown_root", "").lower() == "true":
                orphan += 1
            if role != "grown_artery":
                continue
            l = as_float(row, "length_mm")
            d = as_float(row, "diameter_um")
            r = as_float(row, "length_to_diameter")
            pl = as_float(row, "path_length_mm")
            length.append(l)
            diameter.append(d)
            ld.append(r)
            path_length.append(pl)
            generation.append(as_float(row, "generation"))
            branch_generation.append(as_float(row, "branchpoint_generation"))
            subtree_terms.append(as_float(row, "subtree_terminals"))
            if r > max_ld[0]:
                max_ld = (r, row.get("segment_id", ""))
            if pl > max_path[0]:
                max_path = (pl, row.get("segment_id", ""))

    print("TOPOLOGY")
    print("  roles=" + " ".join(f"{k}:{v}" for k, v in sorted(roles.items())))
    print(f"  orphan_grown_roots={orphan}")
    print(f"  max_grown_length_to_diameter={max_ld[0]:.6g} segment_id={max_ld[1]}")
    print(f"  max_grown_path_length_mm={max_path[0]:.6g} segment_id={max_path[1]}")
    for label, values, units in (
        ("grown_segment_length", length, "mm"),
        ("grown_diameter", diameter, "um"),
        ("grown_length_to_diameter", ld, ""),
        ("grown_path_length", path_length, "mm"),
        ("grown_generation", generation, ""),
        ("grown_branchpoint_generation", branch_generation, ""),
        ("grown_subtree_terminals", subtree_terms, ""),
    ):
        qs = quantiles(values)
        print("  " + label + "=" + " ".join(f"{k}:{v:.6g}{units}" for k, v in qs.items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base", help="Run output directory")
    parser.add_argument("--prefix", default="xcat_right_leg_corrected")
    args = parser.parse_args()
    summarize_progress(args.base)
    summarize_seed_territory(args.base, args.prefix)
    summarize_terminal_paths(args.base, args.prefix)
    summarize_topology(args.base, args.prefix)


if __name__ == "__main__":
    main()
