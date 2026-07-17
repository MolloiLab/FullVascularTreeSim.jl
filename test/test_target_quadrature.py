#!/usr/bin/env python3
"""Regression tests for scripts/analyze_target_quadrature.py."""

from __future__ import annotations

import csv
import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_PATH = os.path.join(REPO_ROOT, "scripts", "analyze_target_quadrature.py")
SPEC = importlib.util.spec_from_file_location("target_quadrature", SCRIPT_PATH)
QUADRATURE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = QUADRATURE
SPEC.loader.exec_module(QUADRATURE)


def synthetic_mask(shape=(5, 4, 3)):
    return QUADRATURE.AUDIT.NrrdMask(
        mask=np.ones(shape, dtype=bool),
        origin_cm=np.asarray((1.0, 2.0, 3.0), dtype=np.float64),
        directions_cm=np.diag((0.1, 0.1, 0.1)),
        raw_path="synthetic.raw",
    )


class TargetQuadratureTests(unittest.TestCase):
    def test_deterministic_reconstruction_uses_column_major_voxel_order(self):
        mask = synthetic_mask((2, 1, 1))
        points = QUADRATURE.deterministic_domain_points(mask, 2)
        expected = np.asarray(((1.0, 2.0, 3.0), (1.1, 2.0, 3.0)))
        np.testing.assert_allclose(points, expected, rtol=0.0, atol=1e-15)

    def test_bcc_reconstruction_is_exact_count_deterministic_and_in_mask(self):
        mask = synthetic_mask()
        first = QUADRATURE.reconstruct_bcc_domain_points(mask, 37, workers=1)
        second = QUADRATURE.reconstruct_bcc_domain_points(mask, 37, workers=1)
        self.assertEqual(first.method, "bcc")
        self.assertEqual(first.points_cm.shape, (37, 3))
        np.testing.assert_array_equal(first.points_cm, second.points_cm)
        index = (first.points_cm - mask.origin_cm) @ np.linalg.inv(
            mask.directions_cm.T
        )
        voxels = np.floor(index + 0.5).astype(np.int64)
        self.assertTrue(np.all(voxels >= 0))
        self.assertTrue(np.all(voxels < np.asarray(mask.mask.shape)))
        self.assertTrue(np.all(mask.mask[voxels[:, 0], voxels[:, 1], voxels[:, 2]]))
        self.assertEqual(
            first.metadata["base_site_count"]
            + first.metadata["supplement_count"],
            37,
        )

    def test_terminal_loader_selects_only_predicted_leaves(self):
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "arterial.csv")
            fieldnames = [
                "segment_id",
                "parent_segment_id",
                "label",
                "x2_cm",
                "y2_cm",
                "z2_cm",
            ]
            rows = [
                (1, 0, "fixed", 0.0, 0.0, 0.0),
                (2, 1, "grown", 1.0, 0.0, 0.0),
                (3, 1, "subdivided", 0.0, 1.0, 0.0),
                (4, 2, "fixed", 2.0, 0.0, 0.0),
            ]
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(fieldnames)
                writer.writerows(rows)
            loaded = QUADRATURE.load_predicted_terminal_endpoints(path)
            self.assertEqual(loaded.segment_rows, 4)
            self.assertEqual(loaded.terminal_rows, 2)
            self.assertEqual(loaded.predicted_terminal_rows, 1)
            np.testing.assert_array_equal(loaded.endpoints_cm, ((0.0, 1.0, 0.0),))

    def test_sampling_method_is_read_from_run_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            with open(
                os.path.join(temp, "run_metadata.txt"), "w", encoding="utf-8"
            ) as handle:
                handle.write("target_sampling_method=body_centered_cubic\n")
            method, path = QUADRATURE.infer_sampling_method(temp)
            self.assertEqual(method, "bcc")
            self.assertEqual(path, os.path.join(temp, "run_metadata.txt"))


if __name__ == "__main__":
    unittest.main()
