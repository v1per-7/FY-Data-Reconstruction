"""Regression tests for same-day masked spatial branches."""
import sys
from pathlib import Path
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"/"reconstruction"))
from fy3c.models.spatial_extra import neighbors, Refine


class SpatialChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(33)

    def test_joint_days_and_bias(self):
        raw = np.full((1,91,25,2),-1,dtype=np.int16)
        raw[0,[2,88],12,0] = [100,200]
        raw[0,[2,45,88],0,0] = [150,210,250]
        raw[0,[2,45],1,0] = [150,210]
        raw[0,[2,88],2,0] = [150,210]
        f,m = neighbors(raw,np.array([0]),np.array([45]))
        self.assertEqual(np.flatnonzero(m[0]).tolist(),[0])
        np.testing.assert_allclose(f[0,0,:2],[.16,.16],atol=1e-6)

    def test_empty_and_invalid_pixels(self):
        f = torch.randn(4,25,10)
        m = torch.zeros(4,25,dtype=torch.bool)
        m[1:,4:9] = True
        b = torch.rand(4)
        q = torch.randn(4,12)
        for mode in ("partial","attention"):
            model = Refine(mode)
            if mode=="partial":
                torch.nn.init.normal_(model.head[-1].weight)
            a = model(f,m,q,b)
            self.assertEqual(a[0],b[0])
            torch.testing.assert_close(a,model(f.masked_fill(~m[...,None],-100),m,q,b))
            a.sum().backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
