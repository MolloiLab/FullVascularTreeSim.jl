#!/usr/bin/env python3
"""Synthetic regression tests for compact-tree capsule clearance."""

from __future__ import annotations

import csv
import importlib.util
import os
import sys
import tempfile
import unittest


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIR = os.path.join(REPO_ROOT, "scripts")
sys.path.insert(0, SCRIPT_DIR)
SCRIPT_PATH = os.path.join(SCRIPT_DIR, "audit_compact_tree_clearance.py")
SPEC = importlib.util.spec_from_file_location("compact_tree_clearance", SCRIPT_PATH)
CLEARANCE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = CLEARANCE
SPEC.loader.exec_module(CLEARANCE)


HEADER = [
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
]


class CompactTreeClearanceTests(unittest.TestCase):
    def audit(self, rows):
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "arterial.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows(rows)
            return CLEARANCE.audit_compact_tree_clearance(
                path, workers=1, batch_size=2
            )

    def test_duplicate_predicted_siblings_are_rejected(self):
        result = self.audit(
            [
                (1, 0, -1, 0, 0, 0, 0, 0, 100, "fixed_input"),
                (2, 1, 0, 0, 0, 1, 0, 0, 20, "grown"),
                (3, 1, 0, 0, 0, 1, 0, 0, 20, "grown"),
            ]
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(result["predicted_duplicate_geometric_child_pairs"], 1)
        self.assertGreaterEqual(
            result["predicted_capsule_clearance_violations"], 1
        )

    def test_resolved_perpendicular_bifurcation_is_local(self):
        result = self.audit(
            [
                (1, 0, -1, 0, 0, 0, 0, 0, 100, "fixed_input"),
                (2, 1, 0, 0, 0, 1, 0, 0, 20, "grown"),
                (3, 1, 0, 0, 0, 0, 1, 0, 20, "grown"),
            ]
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["predicted_capsule_clearance_violations"], 0)
        self.assertGreaterEqual(result["local_junction_overlaps_exempted"], 2)

    def test_murray_enlarged_sibling_may_not_swallow_terminal(self):
        result = self.audit(
            [
                (1, 0, -1, 0, 0, 0, 0, 0, 100, "fixed_input"),
                (2, 1, 0, 0, 0, 0.002, 0, 0, 20, "grown"),
                (3, 1, 0, 0, 0, 0, 0.01, 0, 25.198421, "grown"),
            ]
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(result["predicted_capsule_clearance_violations"], 1)
        self.assertEqual(
            {
                result["violation_examples"][0]["first_segment_id"],
                result["violation_examples"][0]["second_segment_id"],
            },
            {2, 3},
        )

    def test_near_parallel_parent_retracing_is_rejected(self):
        result = self.audit(
            [
                (1, 0, -1, 0, 0, 0, 0, 0, 400, "fixed_input"),
                (2, 1, 0, 0, 0, -0.9, 0.0001, 0, 200, "grown"),
            ]
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(result["predicted_capsule_clearance_violations"], 1)

    def test_connected_fixed_capsule_union_is_a_valid_initial_exit(self):
        result = self.audit(
            [
                (1, 0, -0.02, 0, 0, 0, 0, 0, 100, "fixed_input"),
                (2, 1, 0, 0, 0, 0.01, 0, 0, 100, "fixed_input"),
                (3, 1, 0, 0, 0, 0.02, 0, 0, 20, "grown"),
            ]
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["predicted_capsule_clearance_violations"], 0)
        self.assertGreaterEqual(
            result["committed_xcat_exit_overlaps_exempted"], 1
        )

    def test_fixed_capsule_reentry_after_exit_is_rejected(self):
        result = self.audit(
            [
                (1, 0, -0.02, 0, 0, 0, 0, 0, 100, "fixed_input"),
                (2, 1, 0.03, 0, 0, 0.04, 0, 0, 100, "fixed_input"),
                (3, 1, 0, 0, 0, 0.05, 0, 0, 20, "grown"),
            ]
        )
        self.assertFalse(result["accepted"])
        self.assertGreaterEqual(result["predicted_capsule_clearance_violations"], 1)

    def test_connected_fixed_exit_may_span_multiple_grown_edges(self):
        result = self.audit(
            [
                (1, 0, -0.02, 0, 0, 0, 0, 0, 100, "fixed_input"),
                (2, 1, 0, 0, 0, 0.004, 0, 0, 20, "grown"),
                (3, 2, 0.004, 0, 0, 0.02, 0, 0, 20, "grown"),
            ]
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["predicted_capsule_clearance_violations"], 0)
        self.assertGreaterEqual(
            result["committed_xcat_exit_overlaps_exempted"], 2
        )

    def test_fixed_reentry_after_an_earlier_grown_edge_is_rejected(self):
        result = self.audit(
            [
                (1, 0, -0.02, 0, 0, 0, 0, 0, 100, "fixed_input"),
                (2, 1, 0, 0, 0, 0.02, 0.02, 0, 100, "fixed_input"),
                (3, 2, 0.02, 0.02, 0, 0.03, 0, 0, 100, "fixed_input"),
                (4, 1, 0, 0, 0, 0.01, 0, 0, 20, "grown"),
                (5, 4, 0.01, 0, 0, 0.04, 0, 0, 20, "grown"),
            ]
        )
        self.assertFalse(result["accepted"])
        self.assertGreaterEqual(result["predicted_capsule_clearance_violations"], 1)

    def test_unrelated_grown_fixed_crossing_is_rejected(self):
        result = self.audit(
            [
                (1, 0, -0.02, 0, 0, 0, 0, 0, 100, "fixed_input"),
                (2, 1, 0, 0, 0, 0.03, -0.01, 0, 100, "fixed_input"),
                (3, 2, 0.03, -0.01, 0, 0.03, 0.01, 0, 100, "fixed_input"),
                (4, 1, 0, 0, 0, 0.05, 0, 0, 20, "grown"),
            ]
        )
        self.assertFalse(result["accepted"])
        self.assertGreaterEqual(result["predicted_capsule_clearance_violations"], 1)

    def test_fixed_input_findings_are_reported_without_rewriting_input(self):
        result = self.audit(
            [
                (1, 0, -1, 0, 0, 0, 0, 0, 100, "fixed_input"),
                (2, 1, 0, 0, 0, 1, 0, 0, 20, "fixed_input"),
                (3, 1, 0, 0, 0, 1, 0, 0, 20, "fixed_input"),
            ]
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["predicted_capsule_clearance_violations"], 0)
        self.assertGreaterEqual(
            result["fixed_input_only_capsule_clearance_findings"], 1
        )

    def test_disconnected_compact_roots_fail_the_single_graph_gate(self):
        result = self.audit(
            [
                (1, 0, -1, 0, 0, 0, 0, 0, 20, "fixed_input"),
                (2, 0, 2, 0, 0, 3, 0, 0, 20, "fixed_input"),
            ]
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(result["root_segments"], 2)


if __name__ == "__main__":
    unittest.main()
