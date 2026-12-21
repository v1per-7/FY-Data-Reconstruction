"""Checks for split leakage, paired scoring and thermal protection."""
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts/reconstruction"))
from run_fy3c_saits_comparison import extend_windows, hidden_masks, GPUGuard
from fy3c_saits_training import SAITSPilot


class ComparisonChecks(unittest.TestCase):
    def test_context_does_not_cross_year_split(self):
        dates = [date(2017, 12, 1)+timedelta(days=i) for i in range(100)]
        series = np.arange(100, dtype=np.float32)[:, None]
        starts = np.array([31])
        expanded = extend_windows(series, dates, starts, np.array([0]), 61)
        self.assertTrue(np.isnan(expanded[0, :15]).all())
        np.testing.assert_array_equal(expanded[0, 15:46, 0], series[31:62, 0])

    def test_scoring_masks_are_paired_and_do_not_invent_truth(self):
        core = np.arange(62, dtype=np.float32).reshape(2, 31, 1)
        core[0, 10:20] = np.nan
        core[1] = np.nan
        core[1, 15] = 0.4
        random = np.zeros(core.shape, bool)
        masks = hidden_masks(core, random)
        for name, mask in masks.items():
            self.assertFalse(np.any(mask & ~np.isfinite(core)))
            if name != "random_20pct":
                self.assertFalse(mask[1].any()) # no surviving context in core

    def test_mixed_mask_keeps_context_and_original_missingness(self):
        model = SAITSPilot.__new__(SAITSPilot)
        model.training_mask_mode = "mixed"
        model.block_lengths, model.core_steps, model.mask_rate = (3, 7, 14), 31, 0.2
        model.rng = np.random.default_rng(5)
        model.masking_counts = dict(random=0, block=0, fallback_random=0)
        truth = np.ones((100, 61, 1), np.float32)
        truth[:, ::3] = np.nan
        masked = model._mask_training_batch(truth)
        self.assertFalse(np.any(np.isfinite(masked) & ~np.isfinite(truth)))
        self.assertTrue(np.all(np.isfinite(masked).sum(axis=(1, 2)) > 0))
        self.assertTrue(np.all(np.isfinite(masked).sum(axis=(1, 2)) < np.isfinite(truth).sum(axis=(1, 2))))
        self.assertGreater(model.masking_counts["block"], 0)
        self.assertGreater(model.masking_counts["random"], 0)

    def test_high_temperature_pauses_and_resumes_with_hysteresis(self):
        samples = iter(([76, 50, 150, 25], [70, 0, 150, 5], [64, 0, 150, 5]))
        timer = [0.0]
        def sleep(seconds):
            timer[0] += seconds
        with tempfile.TemporaryDirectory() as folder, patch("torch.cuda.synchronize"):
            guard = GPUGuard(folder, batch_delay=0, query=lambda: next(samples),
                             clock=lambda: timer[0], sleep=sleep)
            guard(force=True)
            self.assertEqual(guard.pause_count, 1)
            self.assertEqual(guard.pause_seconds, 10)
            self.assertEqual(guard.peak_temp, 76)

    def test_unavailable_temperature_stops_work(self):
        with tempfile.TemporaryDirectory() as folder:
            guard = GPUGuard(folder, batch_delay=0, query=lambda: [None, 0, 0, 0])
            with self.assertRaises(RuntimeError):
                guard(force=True)


if __name__ == "__main__":
    unittest.main()
