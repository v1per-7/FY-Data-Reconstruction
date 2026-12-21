"""Check the FY benchmark against the cached centers and frozen 2018 indices."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/reconstruction"))
from fy3c_benchmark_models import CAPACITIES, CenterPrediction
from fy3c_benchmark_protocol import CENTER, OUTPUT, PATCHES, REFERENCE, SCENES, prepare
from run_fy3c_cnn_moderntcn import CNNModernTCN


class IndexProbe(nn.Module):
    def forward(self, x, *args, **kwargs):
        return torch.arange(25).expand(x.shape[0], x.shape[1], 25)


class FYBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.labels, cls.validation, cls.fixed, _, _ = prepare()

    def test_holdout_counts_and_window_separation(self):
        fixed = self.fixed
        self.assertEqual(tuple(len(fixed[k]) for k in ("held_blocks", "held_ids", "buffer_ids", "train_ids")),
                         (66, 880, 164, 3052))
        coords = fixed["coords"]
        train, held = coords[fixed["train_ids"]], coords[fixed["held_ids"]]
        self.assertFalse((np.abs(train[:, None] - held).max(axis=-1) <= 4).any())

    def test_seven_shared_scores_have_no_hidden_values_in_input(self):
        self.assertEqual(CENTER, 12)
        path = OUTPUT / "details/fixed_protocol_2018.npz"
        with np.load(path) as saved, np.load(REFERENCE) as ref, np.load(PATCHES) as patches:
            rows = self.fixed["validation_rows"]
            truth = patches["patch_2018"][rows]
            for scene, (visible, score) in self.validation.items():
                with self.subTest(scene=scene):
                    remove = saved[scene + "_remove"]
                    eligible = np.isfinite(truth[:, :, CENTER]) & remove[:, :, CENTER]
                    np.testing.assert_array_equal(eligible, score)
                    self.assertTrue(np.isnan(visible[remove]).all())
                    np.testing.assert_array_equal(visible[~remove], truth[~remove])
                    index, day = np.where(score)
                    np.testing.assert_array_equal(
                        saved[scene + "_score_index"],
                        np.column_stack((rows[index], ref["pixels_2018"][rows[index]],
                                         ref["starts_2018"][rows[index]] + day)))
            self.assertEqual(len(self.validation), len(SCENES))
            self.assertTrue(np.isnan(self.validation["patch_gap1"][0][:, 15, :]).all())
            self.assertTrue(np.isnan(self.validation["patch_gap14"][0][:, 8:22, :]).all())

    def test_all_neural_adapters_read_center(self):
        class ImputeProbe(IndexProbe):
            def forward(self, x, *args):
                return super().forward(x).unsqueeze(-1)

        x = torch.ones(1, 31, 25)
        for name in ("t1", "helix", "imputeformer"):
            net = CenterPrediction(name, CAPACITIES[name][0])
            net.model = ImputeProbe() if name == "imputeformer" else IndexProbe()
            torch.testing.assert_close(net(x, x.bool()), torch.full((1, 31), 12))

    def test_cnn_reads_middle_of_five_by_five_map(self):
        class MapProbe(nn.Module):
            def forward(self, image):
                side = image.shape[-1]
                return torch.arange(side**2, dtype=image.dtype).reshape(1, 1, side, side).expand(len(image), 8, -1, -1)

        class TimeProbe(nn.Module):
            def forward(self, x, mask=None):
                return x.transpose(1, 2)

        cnn = CNNModernTCN(5)
        cnn.spatial, cnn.temporal = MapProbe(), TimeProbe()
        cnn.readout = nn.Linear(8, 1, bias=False)
        nn.init.constant_(cnn.readout.weight, 1 / 8)
        x = torch.zeros(1, 31, 25)
        torch.testing.assert_close(cnn(x, torch.ones_like(x, dtype=torch.bool)),
                                   torch.full((1, 31), 1.2))


if __name__ == "__main__":
    unittest.main()
