import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"/"reconstruction"))
from fy3c_trust import Head, split, quantile


class GateChecks(unittest.TestCase):
    def test_split_keeps_all_repeated_blocks_together(self):
        a = np.tile(np.arange(276),3)
        out = split(a)
        np.testing.assert_equal(out[:276],out[276:552])
        np.testing.assert_equal(np.bincount(out[:276]),[165,42,69])

    def test_mask_and_fallback(self):
        a = torch.tensor([[1,1,0],[0,0,1],[0,0,0]],dtype=torch.bool)
        x = torch.zeros(3,39)
        v = torch.tensor([[.1,.3,99],[22,22,.2],[2,1,1]])
        p,w = Head(39,"gate")(x,a,v)
        self.assertTrue((w[~a]==0).all())
        self.assertAlmostEqual(float(p[1].detach()),.2)
        self.assertTrue(.1<=p[0]<=.3)
        self.assertFalse(w[2].any())

    def test_finite_sample_rank(self):
        self.assertEqual(quantile(np.arange(10)),9)
        self.assertEqual(quantile(np.arange(19)),17)
