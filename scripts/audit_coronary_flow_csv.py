#!/usr/bin/env python3
"""Memory-bounded structural audit for a FlowContrastSim arterial CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path


REQUIRED = (
    "branch",
    "segment_id",
    "parent_segment_id",
    "x1_cm",
    "y1_cm",
    "z1_cm",
    "x2_cm",
    "y2_cm",
    "z2_cm",
    "length_mm",
    "diameter_um",
    "label",
)


def audit(path: Path, expected_terminal_um: float) -> dict[str, object]:
    # Low two bits are child count; bit 4 marks an expected-diameter row. This
    # costs one byte per segment even for hundred-million-row FlowSim inputs.
    flags = bytearray([0])
    roots = 0
    rows = 0
    branch = None
    minimum_diameter = math.inf
    maximum_diameter = 0.0
    expected_diameter_rows = 0
    labels_at_expected_diameter: set[str] = set()

    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"empty CSV: {path}") from exc
        indices = {name: header.index(name) for name in REQUIRED}

        for line_number, cells in enumerate(reader, start=2):
            rows += 1
            segment_id = int(cells[indices["segment_id"]])
            parent_id = int(cells[indices["parent_segment_id"]])
            if segment_id != rows:
                raise ValueError(
                    f"{path}:{line_number}: segment_id {segment_id} is not sequential {rows}"
                )
            if parent_id == 0:
                roots += 1
            elif not 0 < parent_id < segment_id:
                raise ValueError(
                    f"{path}:{line_number}: invalid parent {parent_id} for segment {segment_id}"
                )
            else:
                child_count = flags[parent_id] & 0x03
                if child_count >= 2:
                    raise ValueError(
                        f"{path}:{line_number}: parent {parent_id} has more than two children"
                    )
                flags[parent_id] += 1

            row_branch = cells[indices["branch"]]
            if branch is None:
                branch = row_branch
            elif row_branch != branch:
                raise ValueError(
                    f"{path}:{line_number}: branch changed from {branch!r} to {row_branch!r}"
                )

            coordinates = [
                float(cells[indices[name]])
                for name in (
                    "x1_cm", "y1_cm", "z1_cm", "x2_cm", "y2_cm", "z2_cm"
                )
            ]
            length_mm = float(cells[indices["length_mm"]])
            diameter_um = float(cells[indices["diameter_um"]])
            if not all(
                math.isfinite(value)
                for value in (*coordinates, length_mm, diameter_um)
            ):
                raise ValueError(f"{path}:{line_number}: non-finite geometry")
            if length_mm <= 0.0 or diameter_um <= 0.0:
                raise ValueError(
                    f"{path}:{line_number}: non-positive length or diameter"
                )
            chord_mm = 10.0 * math.dist(coordinates[:3], coordinates[3:])
            tolerance_mm = max(2.0e-5, 2.0e-6 * max(chord_mm, length_mm))
            if abs(chord_mm - length_mm) > tolerance_mm:
                raise ValueError(
                    f"{path}:{line_number}: length {length_mm} mm disagrees with chord {chord_mm} mm"
                )

            minimum_diameter = min(minimum_diameter, diameter_um)
            maximum_diameter = max(maximum_diameter, diameter_um)
            is_expected = math.isclose(
                diameter_um,
                expected_terminal_um,
                rel_tol=1.0e-8,
                abs_tol=1.0e-6,
            )
            flags.append(0x10 if is_expected else 0)
            if is_expected:
                expected_diameter_rows += 1
                labels_at_expected_diameter.add(cells[indices["label"]])

    if rows == 0:
        raise ValueError(f"no data rows: {path}")
    if roots != 1:
        raise ValueError(f"{path}: expected one root, found {roots}")
    terminal_rows = sum(1 for value in flags[1:] if (value & 0x03) == 0)
    expected_terminal_rows = sum(1 for value in flags[1:] if value == 0x10)
    internal_expected_rows = expected_diameter_rows - expected_terminal_rows
    if expected_terminal_rows == 0:
        raise ValueError(f"{path}: no {expected_terminal_um} um terminal rows")
    if internal_expected_rows != 0:
        raise ValueError(
            f"{path}: {internal_expected_rows} expected-diameter rows have children"
        )

    return {
        "status": "pass",
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "branch": branch,
        "rows": rows,
        "roots": roots,
        "terminal_rows_all_labels": terminal_rows,
        "predicted_terminal_rows_at_expected_diameter": expected_terminal_rows,
        "expected_terminal_diameter_um": expected_terminal_um,
        "minimum_diameter_um": minimum_diameter,
        "maximum_diameter_um": maximum_diameter,
        "labels_at_expected_diameter": sorted(labels_at_expected_diameter),
        "parent_before_child": True,
        "maximum_children": 2,
        "flowcontrast_parent_id_contract": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--expected-terminal-um", type=float, default=8.0)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    if not args.csv.is_file():
        parser.error(f"CSV does not exist: {args.csv}")
    if args.expected_terminal_um <= 0.0:
        parser.error("--expected-terminal-um must be positive")
    partial = Path(str(args.summary) + ".partial")
    if args.summary.exists() or partial.exists():
        parser.error(f"refusing to overwrite summary: {args.summary}")

    result = audit(args.csv, args.expected_terminal_um)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(partial, args.summary)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

