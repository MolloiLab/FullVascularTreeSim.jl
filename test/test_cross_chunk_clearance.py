#!/usr/bin/env python3
"""Synthetic regression tests for cross-chunk capsule clearance."""

from __future__ import annotations

import csv
import importlib.util
import os
import sys
import tempfile
import unittest


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_PATH = os.path.join(REPO_ROOT, "scripts", "audit_cross_chunk_clearance.py")
SPEC = importlib.util.spec_from_file_location("cross_chunk_clearance", SCRIPT_PATH)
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

TOPOLOGY_HEADER = [
    "segment_id",
    "parent_segment_id",
    "length_mm",
    "diameter_um",
    "label",
]


class CrossChunkClearanceTests(unittest.TestCase):
    def write_rows(self, path, final_endpoint):
        rows = [
            (1, 0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, "grown"),
            (2, 1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 100.0, "grown"),
            (3, 1, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 100.0, "grown"),
            (4, 2, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 20.0, "subdivided"),
            (5, 4, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 20.0, "subdivided"),
            (6, 3, 0.0, -1.0, 0.0, *final_endpoint, 20.0, "subdivided"),
        ]
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADER)
            writer.writerows(rows)

    def test_crossing_different_chunks_is_rejected_and_same_chunk_is_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "arterial.csv")
            self.write_rows(path, (1.0, 1.0, 0.0))
            result = CLEARANCE.audit_cross_chunk_clearance(
                path, workers=1, batch_size=2
            )
            self.assertFalse(result["accepted"])
            self.assertEqual(result["generated_segment_rows"], 3)
            self.assertEqual(result["generated_chunks"], 2)
            self.assertGreaterEqual(result["same_chunk_pairs_skipped"], 1)
            self.assertEqual(result["cross_chunk_capsule_clearance_violations"], 1)

    def test_separated_chunks_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "arterial.csv")
            self.write_rows(path, (1.0, -1.0, 0.0))
            result = CLEARANCE.audit_cross_chunk_clearance(
                path, workers=1, batch_size=2
            )
            self.assertTrue(result["accepted"])
            self.assertEqual(result["cross_chunk_capsule_clearance_violations"], 0)
            self.assertEqual(
                result["generated_to_compact_capsule_clearance_violations"], 0
            )

    def test_generated_crossing_unrelated_compact_segment_is_rejected(self):
        rows = [
            (1, 0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, "grown"),
            (2, 1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 100.0, "grown"),
            (3, 1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 100.0, "grown"),
            (4, 2, 0.0, 1.0, 0.0, 1.0, -1.0, 0.0, 20.0, "subdivided"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "arterial.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows(rows)
            result = CLEARANCE.audit_cross_chunk_clearance(
                path, workers=1, batch_size=2
            )
            self.assertFalse(result["accepted"])
            self.assertEqual(result["cross_chunk_capsule_clearance_violations"], 0)
            self.assertEqual(
                result["generated_to_compact_capsule_clearance_violations"], 1
            )
            self.assertGreaterEqual(
                result["generated_to_compact_direct_parents_skipped"], 1
            )

    def test_short_ancestor_gap_is_local_tubular_continuity(self):
        rows = [
            (1, 0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 200.0, "grown"),
            (2, 1, 0.0, 0.0, 0.0, 0.001, 0.0, 0.0, 20.0, "grown"),
            (3, 2, 0.001, 0.0, 0.0, 0.002, 0.0, 0.0, 20.0, "subdivided"),
            (4, 3, 0.002, 0.0, 0.0, 0.02, 0.0, 0.0, 20.0, "subdivided"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "arterial.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows(rows)
            result = CLEARANCE.audit_cross_chunk_clearance(path, workers=1)
            self.assertTrue(result["accepted"])
            self.assertEqual(
                result["generated_to_compact_capsule_clearance_violations"], 0
            )
            self.assertGreaterEqual(
                result["generated_to_compact_local_topology_overlaps_skipped"], 2
            )

    def test_terminal_leaf_must_resolve_outside_parent_lumen(self):
        rows = [
            (1, 0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 200.0, "grown"),
            (2, 1, 0.0, 0.0, 0.0, 0.001, 0.0, 0.0, 20.0, "grown"),
            (3, 2, 0.001, 0.0, 0.0, 0.002, 0.0, 0.0, 20.0, "subdivided"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "arterial.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows(rows)
            result = CLEARANCE.audit_cross_chunk_clearance(path, workers=1)
            self.assertFalse(result["accepted"])
            self.assertEqual(
                result["generated_terminal_leaves_inside_compact_lumen"], 1
            )

    def test_ld_split_compact_rows_reconstruct_one_local_capsule(self):
        rows = [
            (1, 0, -0.02, 0.0, 0.0, -0.01, 0.0, 0.0, 20.0, "grown"),
            (2, 1, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, "grown"),
            (3, 2, 0.0, 0.0, 0.0, -0.015, 0.0, 0.0, 20.0, "subdivided"),
            (4, 3, -0.015, 0.0, 0.0, -0.015, 0.02, 0.0, 20.0, "subdivided"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "unit_arterial_segments.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows(rows)
            topology_path = os.path.join(temp, "unit_topology_audit.csv")
            with open(topology_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(TOPOLOGY_HEADER)
                writer.writerow((1, 0, 0.2, 20.0, "grown"))
            result = CLEARANCE.audit_cross_chunk_clearance(path, workers=1)
            self.assertTrue(result["accepted"])
            self.assertEqual(
                result["compact_logical_mapping_source"], topology_path
            )
            self.assertEqual(
                result["generated_to_compact_capsule_clearance_violations"], 0
            )

    def test_production_named_export_requires_unsplit_topology(self):
        rows = [
            (1, 0, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, "grown"),
            (2, 1, 0.0, 0.0, 0.0, 0.0, 0.02, 0.0, 20.0, "subdivided"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "unit_arterial_segments.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "companion unsplit topology"):
                CLEARANCE.audit_cross_chunk_clearance(path, workers=1)

    def test_topology_boundary_prevents_collinear_ancestor_exemption(self):
        rows = [
            (1, 0, -0.02, 0.0, 0.0, -0.01, 0.0, 0.0, 20.0, "grown"),
            (2, 1, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, "grown"),
            (3, 2, 0.0, 0.0, 0.0, -0.015, 0.0, 0.0, 20.0, "subdivided"),
            (4, 3, -0.015, 0.0, 0.0, -0.015, 0.02, 0.0, 20.0, "subdivided"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "unit_arterial_segments.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows(rows)
            topology_path = os.path.join(temp, "unit_topology_audit.csv")
            with open(topology_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(TOPOLOGY_HEADER)
                writer.writerow((1, 0, 0.1, 20.0, "grown"))
                writer.writerow((2, 1, 0.1, 20.0, "grown"))
            result = CLEARANCE.audit_cross_chunk_clearance(path, workers=1)
            self.assertFalse(result["accepted"])
            self.assertGreaterEqual(
                result["generated_to_compact_capsule_clearance_violations"], 1
            )

    def test_distant_ancestor_self_contact_is_rejected(self):
        rows = [
            (1, 0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, "grown"),
            (2, 1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 20.0, "grown"),
            (3, 2, 1.0, 0.0, 0.0, -0.5, 0.001, 0.0, 20.0, "subdivided"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "arterial.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows(rows)
            result = CLEARANCE.audit_cross_chunk_clearance(path, workers=1)
            self.assertFalse(result["accepted"])
            self.assertGreaterEqual(
                result["generated_to_compact_capsule_clearance_violations"], 1
            )

    def test_generated_route_cannot_use_compact_sibling_as_local_lumen(self):
        rows = [
            (1, 0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 200.0, "grown"),
            (2, 1, 0.0, 0.0, 0.0, 0.001, 0.0, 0.0, 20.0, "grown"),
            (3, 1, 0.0, 0.0, 0.0, 0.0, 0.001, 0.0, 200.0, "grown"),
            (4, 2, 0.001, 0.0, 0.0, 0.002, 0.0, 0.0, 20.0, "subdivided"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "arterial.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                writer.writerows(rows)
            result = CLEARANCE.audit_cross_chunk_clearance(path, workers=1)
            self.assertFalse(result["accepted"])
            self.assertGreaterEqual(
                result["generated_to_compact_capsule_clearance_violations"], 1
            )


if __name__ == "__main__":
    unittest.main()
