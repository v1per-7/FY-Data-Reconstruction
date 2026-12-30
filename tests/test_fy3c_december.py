"""Small CPU-only checks for the paired December runs."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "reconstruction"))

from fy3c.models.cnn import CNNModernTCN
from fy3c_december import Capacity, ExtendedCNN


class DecemberTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        self.x = torch.randn(3, 91, 51)
        self.x[:, :, 25:50] = 1
        self.x[:, 30:61, 12] = 0
        self.x[:, 30:61, 37] = 0

    def test_old_window_and_extended_context(self):
        legacy = CNNModernTCN(5).eval()
        self.assertEqual(legacy.temporal.seq_len, 31)
        model = ExtendedCNN("direct91").eval()
        a = model(self.x)
        self.assertEqual(tuple(a.shape), (3,31))
        self.x[:, :, 50] += 3
        torch.testing.assert_close(model(self.x), a)
        self.x[:, 0, 12] += 2
        self.assertFalse(torch.allclose(model(self.x), a))

    def test_centered_residual_starts_at_base(self):
        model = ExtendedCNN("res91").eval()
        torch.testing.assert_close(model(self.x), self.x[:,30:61,50])

    def test_no_if_or_missing_scale_contribution(self):
        z = torch.randn(4, 31, 3, 45)
        z[...,0] = 1
        z[:,:,0,0] = 0
        other = z.clone()
        other[:,:,0,1:] = -7
        other[...,[30,40]] = 5
        for mode in ("linear_gate","wide"):
            m = Capacity(mode).eval()
            torch.testing.assert_close(m(z), m(other))


if __name__ == "__main__":
    unittest.main()
