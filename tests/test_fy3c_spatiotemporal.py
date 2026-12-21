import sys
from pathlib import Path
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/reconstruction"))
from run_fy3c_spatiotemporal_pilot import (
    CENTER_3, CENTER_5, PATCH_3, CenterModernTCN, extract_patches,
    make_hidden_training, neighbor_mean_fallback, support_diagnostics,
)
from report_fy3c_spatiotemporal_pilot import make_eval_input, bootstrap_difference


class SpatialPilotChecks(unittest.TestCase):
    def test_patch_channels_are_row_major_and_center_matches(self):
        grid = np.arange(49, dtype=np.float32).reshape(7, 7)
        patch = extract_patches(grid, np.array([3]), np.array([3]), radius=2)
        self.assertEqual(patch.shape, (1, 25))
        self.assertEqual(patch[0, CENTER_5], grid[3, 3])
        np.testing.assert_array_equal(patch[0, PATCH_3], [16, 17, 18, 23, 24, 25, 30, 31, 32])

    def test_training_mask_hides_center_only(self):
        values = np.ones((8, 31, 9), dtype=np.float32)
        rng = np.random.default_rng(8)
        x, hidden = make_hidden_training(values, rng)
        self.assertTrue(hidden.any())
        self.assertTrue(np.isnan(x[:, :, CENTER_3][hidden]).all())
        for channel in range(9):
            if channel != CENTER_3:
                self.assertTrue(np.isfinite(x[:, :, channel]).all())

    def test_masked_values_do_not_change_predictions(self):
        torch.set_num_threads(2)
        model = CenterModernTCN(9, 31).eval()
        values = torch.randn(2, 31, 9)
        visible = torch.ones_like(values, dtype=torch.bool)
        visible[:, 10:20, CENTER_3] = False
        changed = values.clone()
        changed[~visible] = 1000
        with torch.no_grad():
            first, second = model(values, visible), model(changed, visible)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_all_missing_neighbor_channel_has_finite_model_output_and_gradient(self):
        torch.set_num_threads(2)
        model = CenterModernTCN(9, 31)
        values = torch.randn(2, 31, 9)
        visible = torch.ones_like(values, dtype=torch.bool)
        visible[:, :, 0] = False
        output = model(values, visible)
        self.assertEqual(tuple(output.shape), (2, 31, 9))
        self.assertTrue(torch.isfinite(output).all())
        output[:, :, CENTER_3].square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_neighbor_baseline_never_uses_hidden_center_value(self):
        patches = np.ones((2, 3, 9), dtype=np.float32)
        patches[:, :, CENTER_3] = 0.7
        hidden = np.zeros((2, 3), dtype=bool)
        hidden[:, 1] = True
        linear = np.zeros((2, 3), dtype=np.float32)
        result, used = neighbor_mean_fallback(patches, hidden, linear)
        self.assertTrue(np.allclose(result[hidden], 1.0))
        self.assertTrue(used[hidden].all())

    def test_pressure_mask_removes_all_spatial_channels_for_calendar_gap(self):
        patches = np.ones((2, 31, 9), dtype=np.float32)
        hide = np.zeros((2, 31), bool)
        hide[:, 12:19] = True
        center = make_eval_input(patches, hide, "center_only", "gap_7d")
        block = make_eval_input(patches, hide, "patch_block", "gap_7d")
        self.assertTrue(np.isnan(block[:, 12:19]).all())
        self.assertTrue(np.isfinite(center[:, 12:19, 0]).all())
        np.testing.assert_equal(center[:, :, CENTER_3], block[:, :, CENTER_3])

    def test_support_excludes_center_and_deduplicates_pixel_dates(self):
        patches = np.ones((2, 31, 25), np.float32)
        patches[:, :, CENTER_5] = np.nan
        rows, targets = support_diagnostics(patches, patches[:, :, CENTER_5],
                                            np.array([0, 0]), np.array([0, 0]), np.array([0]))
        row = next(r for r in rows if r["neighborhood"] == "3x3" and r["observation_group"] is None)
        self.assertEqual(row["neighbor_pixels"], 8)
        self.assertEqual(row["mean_available_neighbors"], 8)
        self.assertEqual(int(targets.sum()), 31)

    def test_pixel_bootstrap_has_zero_difference_for_identical_predictions(self):
        truth = np.arange(12)/100
        prediction = truth+.01
        result = bootstrap_difference(np.stack([prediction]*3), prediction, truth,
                                      np.repeat(np.arange(4), 3), reps=20)
        self.assertAlmostEqual(result["rmse_difference"], 0)
        self.assertAlmostEqual(result["ci95_lower"], 0)
        self.assertAlmostEqual(result["ci95_upper"], 0)


if __name__ == "__main__":
    unittest.main()
