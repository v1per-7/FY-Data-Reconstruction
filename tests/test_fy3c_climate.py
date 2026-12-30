"""Synthetic checks for the short-history FY seasonal prior."""
from datetime import date
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "reconstruction"))
from fy3c_climate import harmonics, nearby, phase, prior


class ClimateTests(unittest.TestCase):
    def test_same_month_and_day(self):
        self.assertEqual(phase(date(2016, 3, 1)), phase(date(2019, 3, 1)))

    def test_equal_year_weights_and_minimum_support(self):
        h = np.full((2, 4, 365), np.nan)
        h[:, 0, :] = 0.1
        h[:, 1, :2] = 0.5
        h[0, 1, -1] = 0.5
        v, n, sd, days = nearby(h, np.arange(2), np.zeros(2, int), 7)
        np.testing.assert_allclose(v, [0.3, np.nan])
        np.testing.assert_array_equal(n, [2, 1])
        np.testing.assert_array_equal(days, [18, 15])
        self.assertAlmostEqual(sd[0], np.std([0.1, 0.5], ddof=1))

    def test_fit_and_insufficient_seasons(self):
        x = np.arange(365) * 2 * np.pi / 365
        y = 0.2 + 0.1*np.sin(x) - 0.03*np.cos(2*x)
        h = np.broadcast_to(y, (2, 4, 365)).copy()
        h[1, :, 120:] = np.nan
        v, _, _, _ = harmonics(h, np.arange(2), np.array([20, 20]))
        np.testing.assert_allclose(v, [y[20], np.nan])

    def test_fallback(self):
        d = {k:np.full(3, np.nan) for k in ("mean7", "mean15", "mean30", "harmonic")}
        d["mean7"][0] = 0
        d["mean30"][:2] = 0.3
        v, s = prior(d, "mean7")
        np.testing.assert_allclose(v, [0, 0.3, np.nan])
        np.testing.assert_array_equal(s, ["mean7", "mean30", "none"])
