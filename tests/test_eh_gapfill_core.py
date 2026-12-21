"""Analytical checks of the reading-based EH core; no real-data accuracy claim."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts/reconstruction"))
from eh_gapfill_core import (
    EHConfig, EH_SPATIAL, UNFILLED, OBSERVED, TEMPORAL_NEAREST,
    fill_spatial, fill_temporal_nearest, reference_difference_sdi,
    temporal_outlier_mask,
)


class EHCoreChecks(unittest.TestCase):
    def test_additive_field_is_recovered_exactly_without_changing_observations(self):
        reference = np.arange(25, dtype=float).reshape(5, 5)*.005+.1
        expected = reference+.03
        target = expected.copy()
        target[2, 2] = np.nan
        before = target.copy()
        # SDI is zero in an exactly additive field; epsilon must keep it stable.
        result = fill_spatial(target, reference[None])
        self.assertAlmostEqual(result.vsm[2, 2], expected[2, 2], places=12)
        self.assertEqual(result.source_flag[2, 2], EH_SPATIAL)
        self.assertEqual(result.candidate_count[2, 2], 8)
        self.assertEqual(result.window_side[2, 2], 3)
        np.testing.assert_array_equal(result.vsm[np.isfinite(before)], before[np.isfinite(before)])
        np.testing.assert_equal(target, before)

    def test_three_indexes_produce_the_expected_weighted_estimate(self):
        # Two donors: their estimates are .3 and .2; distances 1 and 2;
        # similarities .1 and .2 with offset .1; SDI is .1. Weights 100:25.
        reference = np.full((5, 5), np.nan)
        target = reference.copy()
        reference[2, 2] = .2
        reference[2, 3], target[2, 3] = .2, .3
        reference[2, 4], target[2, 4] = .3, .3
        config = EHConfig(window_sizes=(5,), min_target_valid=2, min_overlap=2, similarity_offset=.1)
        result = fill_spatial(target, reference[None], config, reference_sdi=np.array([.1]))
        self.assertAlmostEqual(result.vsm[2, 2], .28, places=12)

    def test_large_gap_expands_window_and_does_not_reuse_predictions(self):
        reference = np.full((5, 5), .2)
        target = reference+.03
        target[1:4, 1:4] = np.nan
        result = fill_spatial(target, reference[None], EHConfig(window_sizes=(3, 5)))
        self.assertEqual(result.window_side[2, 2], 5)
        self.assertEqual(result.candidate_count[2, 2], 16)
        np.testing.assert_allclose(result.vsm, .23, rtol=0, atol=1e-12)

    def test_missing_reference_at_target_and_empty_target_remain_unfilled(self):
        reference = np.full((3, 3), .2)
        target = reference.copy()
        reference[1, 1] = target[1, 1] = np.nan
        result = fill_spatial(target, reference[None], EHConfig(window_sizes=(3,)))
        self.assertTrue(np.isnan(result.vsm[1, 1]))
        self.assertEqual(result.source_flag[1, 1], UNFILLED)
        empty = fill_spatial(np.full((3, 3), np.nan), np.ones((1, 3, 3)))
        self.assertTrue(np.isnan(empty.vsm).all())

    def test_sdi_uses_only_common_visible_observations(self):
        target = np.array([[.1, .3], [np.nan, .8]])
        references = np.array([[[.0, .1], [.99, np.nan]]])
        self.assertAlmostEqual(reference_difference_sdi(target, references, 2)[0], .05)
        self.assertTrue(np.isnan(reference_difference_sdi(target, references, 3)[0]))

    def test_nearest_time_uses_calendar_distance_and_averages_only_ties(self):
        # Linear interpolation on the first gap would give .2333, not .2.
        values = np.array([[.2, np.nan], [np.nan, np.nan], [np.nan, np.nan], [.3, np.nan]])
        result, flags = fill_temporal_nearest(values, [0, 1, 1.5, 3])
        self.assertAlmostEqual(result[1, 0], .2)
        self.assertAlmostEqual(result[2, 0], .25)
        self.assertTrue(np.isnan(result[:, 1]).all())
        self.assertEqual(flags[0, 0], OBSERVED)
        self.assertEqual(flags[1, 0], TEMPORAL_NEAREST)
        self.assertTrue((flags[:, 1] == UNFILLED).all())
        capped, _ = fill_temporal_nearest(values, [0, 1, 1.5, 3], max_distance_days=.5)
        self.assertTrue(np.isnan(capped[1:3, 0]).all())

    def test_outlier_filter_excludes_target_and_requires_neighbors(self):
        values = np.array([[.2, np.nan], [.9, .9], [.2, np.nan]])
        clean, removed = temporal_outlier_mask(values, [0, 1, 2], radius_days=1, threshold=.5, min_neighbors=2)
        self.assertTrue(removed[1, 0])
        self.assertTrue(np.isnan(clean[1, 0]))
        self.assertEqual(clean[1, 1], .9)  # No neighbors: not classified as an outlier.
        self.assertEqual(values[1, 0], .9)


if __name__ == "__main__":
    unittest.main()
