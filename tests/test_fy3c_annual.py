"""Numerical pairing and threshold/provenance regression checks."""
import contextlib
import importlib.util
import io
from pathlib import Path
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1] / 'scripts/exploration/analyze_fy3c_orbit_relationship_2016_annual.py'
SPEC = importlib.util.spec_from_file_location('fy3c_annual', PATH)
annual = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(annual)


class AnnualTests(unittest.TestCase):
    def test_online_pairing_matches_direct_numpy(self):
        rng = np.random.default_rng(12)
        a = rng.normal(size=(40, 2, 3))
        d = 0.7 * a + rng.normal(size=a.shape)
        a[::3, 0, 0] = np.nan
        d[::4, 0, 0] = np.inf
        a[:, 0, 1] = 2.0  # constant series must stay undefined
        pairs = rng.random(size=a.shape) > 0.3
        pairs[:, 1, 0] = False
        pairs[:2, 1, 0] = True  # two-pair diagnostic case
        acc = annual.PairedAccumulator((2, 3))
        for x, y, ok in zip(a, d, pairs):
            acc.update(x, y, ok)
        result = acc.finish()
        for row, col in np.ndindex((2, 3)):
            ok = pairs[:, row, col] & np.isfinite(a[:, row, col]) & np.isfinite(d[:, row, col])
            x, y = a[ok, row, col], d[ok, row, col]
            self.assertEqual(result['paired_days'][row, col], len(x))
            self.assertAlmostEqual(result['bias'][row, col], np.mean(x-y))
            self.assertAlmostEqual(result['rmse'][row, col], np.sqrt(np.mean((x-y)**2)))
            if np.std(x) == 0 or np.std(y) == 0:
                self.assertTrue(np.isnan(result['pearson'][row, col]))
            else:
                self.assertAlmostEqual(result['pearson'][row, col], np.corrcoef(x, y)[0, 1])
        self.assertAlmostEqual(abs(result['pearson'][1, 0]), 1)

    def test_provenance_distinguishes_unobservable_from_relaxable(self):
        result = {
            'paired_days': np.array([[0, 0, 1, 30, 2, 5, 29, 30]]),
            'union_days': np.array([[0, 7, 3, 35, 4, 10, 35, 40]]),
            'pearson': np.array([[np.nan, np.nan, np.nan, np.nan, 1., .8, .7, .6]]),
        }
        status, _ = annual.support_classes(result, 30, 5)
        np.testing.assert_array_equal(status, [[0, 1, 2, 3, 4, 5, 5, 6]])
        # Changing the display cutoff must not invent Pearson in undefined cells.
        relaxed, _ = annual.support_classes(result, 30, 2)
        np.testing.assert_array_equal(relaxed[:, :4], status[:, :4])
        self.assertEqual(relaxed[0, 4], 5)

    def test_custom_threshold_selection_and_invalid_cli(self):
        args = annual.parse_args(['--main-threshold', '45', '--display-min-pairs', '7',
                                  '--thresholds', '12', '12', '3'])
        self.assertEqual(args.thresholds, [3, 7, 12, 45])
        for argv in (['--display-min-pairs', '1'], ['--display-min-pairs', '31'],
                     ['--main-threshold', '367']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                annual.parse_args(argv)


if __name__ == '__main__':
    unittest.main()
