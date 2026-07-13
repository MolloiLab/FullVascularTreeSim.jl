#!/usr/bin/env python3
"""Synthetic regression tests for scripts/audit_final_geometry_coverage.py."""

from __future__ import annotations

import csv
import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT_PATH = os.path.join(REPO_ROOT, "scripts", "audit_final_geometry_coverage.py")
SPEC = importlib.util.spec_from_file_location("final_geometry_audit", AUDIT_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)
AUDIT.require_numeric_deps()


HEADER = [
    "branch",
    "segment_id",
    "parent_segment_id",
    "x1_cm",
    "y1_cm",
    "z1_cm",
    "x2_cm",
    "y2_cm",
    "z2_cm",
    "xmid_cm",
    "ymid_cm",
    "zmid_cm",
    "length_mm",
    "diameter_um",
    "label",
]


def segment_row(segment_id, parent_id, start, end, diameter_um=1000.0, label="grown"):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    midpoint = 0.5 * (start + end)
    return [
        "Synthetic",
        segment_id,
        parent_id,
        *start,
        *end,
        *midpoint,
        10.0 * np.linalg.norm(end - start),
        diameter_um,
        label,
    ]


def exact_brute_distance(points, rows):
    best = np.full(len(points), np.inf)
    for row in rows:
        start = np.asarray(row[3:6], dtype=float)
        end = np.asarray(row[6:9], dtype=float)
        vector = end - start
        denominator = float(vector @ vector)
        parameter = ((points - start) @ vector) / denominator
        parameter = np.clip(parameter, 0.0, 1.0)
        closest = start + parameter[:, None] * vector
        best = np.minimum(best, np.linalg.norm(points - closest, axis=1))
    return best


class FinalGeometryAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.rows = [
            segment_row(1, 0, (-1.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            segment_row(2, 1, (0.0, 0.0, 0.0), (1.0, 1.0, 0.0)),
            segment_row(3, 1, (0.0, 0.0, 0.0), (1.0, -1.0, 0.0)),
        ]
        self.csv_path = os.path.join(self.temp.name, "arterial.csv")
        self.write_rows(self.rows)

    def tearDown(self):
        self.temp.cleanup()

    def write_rows(self, rows):
        with open(self.csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADER)
            writer.writerows(rows)

    def build_geometry(self):
        return AUDIT.stream_geometry_index(
            self.csv_path,
            self.temp.name,
            segment_stride=1,
            max_diameter_um=None,
            max_segment_rows=None,
            max_primitive_length_cm=0.1,
            degenerate_length_cm=1e-6,
            buffer_rows=7,
        )

    def test_exact_distance_and_valid_topology(self):
        geometry = self.build_geometry()
        topology = AUDIT.complete_topology_audit(
            geometry,
            self.temp.name,
            max_children_allowed=2,
            max_length_to_diameter_allowed=25.0,
        )
        self.assertTrue(topology["topology_valid"])
        self.assertEqual(topology["root_segments"], 1)
        self.assertEqual(topology["terminal_segments"], 2)
        self.assertEqual(topology["predicted_terminal_segments"], 2)
        self.assertEqual(topology["fixed_terminal_segments"], 0)
        self.assertEqual(topology["max_children"], 2)

        rng = np.random.default_rng(20260709)
        points = 4.0 * rng.random((200, 3)) - 2.0
        indexed, search = AUDIT.exact_coverage_distances(
            points,
            geometry,
            initial_candidate_k=2,
            batch_size=37,
            workers=1,
        )
        brute = exact_brute_distance(points, self.rows)
        np.testing.assert_allclose(indexed, brute, rtol=0.0, atol=1e-12)
        self.assertGreaterEqual(search["max_candidate_k"], 2)

    def test_third_child_is_rejected_by_topology_contract(self):
        invalid_rows = self.rows + [
            segment_row(4, 1, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        ]
        self.write_rows(invalid_rows)
        geometry = self.build_geometry()
        topology = AUDIT.complete_topology_audit(
            geometry,
            self.temp.name,
            max_children_allowed=2,
            max_length_to_diameter_allowed=25.0,
        )
        self.assertFalse(topology["topology_valid"])
        self.assertEqual(topology["max_children"], 3)
        self.assertEqual(topology["multifurcations"], 1)


if __name__ == "__main__":
    unittest.main()
