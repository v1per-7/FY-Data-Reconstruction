"""CPU regressions for the current FY-3C models. No local archive is needed."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "reconstruction"))

from fy3c.features import encode, time_bounds
from fy3c.inference import forecast, load_blends, prior_batch, reconstruct, stored
from fy3c.models.blend import Blend
from fy3c.models.residual import model_for
from fy3c.observations import composite
from fy3c.sampling import draw_donors
from fy3c.windows import CORE, apply_mask, targets, view


class MaskTests(unittest.TestCase):
    def test_merge_preserves_zero(self):
        pairs = np.array([[0, -1], [-1, 200], [100, 300], [-1, -1]], dtype="i2")
        np.testing.assert_allclose(composite(pairs), [0, 0.2, 0.2, np.nan])

    def test_donor_requires_five_common_dates_on_matching_orbits(self):
        meta = np.array([[0, 0, 1], [5, 5, 2]])
        obs = np.zeros((2, 31, 2), bool)
        obs[0, :6, 0] = True
        obs[1, 1:7, 0] = True

        def draw(values):
            return draw_donors(values, meta, np.random.default_rng(19), attempts=40)

        np.testing.assert_array_equal(draw(obs), [1, 0])
        np.testing.assert_array_equal(draw(obs.any(-1)), [1, 0])
        obs[1, 1] = [False, True]
        np.testing.assert_array_equal(draw(obs), [-1, -1])
        meta[1, 2] = 1
        np.testing.assert_array_equal(draw(obs.any(-1)), [-1, -1])
        meta[1] = [4, 4, 2]
        np.testing.assert_array_equal(draw(obs.any(-1)), [-1, -1])

    def test_packed_mask_and_labels(self):
        raw = np.full((1, 91, 25, 2), 200, dtype="i2")
        raw[:, 42, 12] = -1
        raw[:, 44, 12, 1] = -1
        valid = np.ones_like(raw, bool)
        valid[:, [29, 30, 31, 41, 42, 43, 61], 12] = False
        # Only the donor's D orbit exists on day 44. Do not score this mismatch.
        valid[:, 44, 12, 0] = False
        with tempfile.TemporaryDirectory() as folder:
            np.savez(
                Path(folder) / "2019.npz",
                raw=raw,
                valid=np.packbits(valid.reshape(1, -1), axis=1),
                meta=np.zeros((1, 3)),
                donor=np.array([[0]]),
            )
            original, x, score, meta = view(2019, folder=Path(folder))
        np.testing.assert_array_equal(x, np.where(valid, raw, -1))
        np.testing.assert_array_equal(np.flatnonzero(score), [30, 31, 41, 43])
        _, labels, _ = targets(original, x, score, meta)
        np.testing.assert_array_equal(labels[0, [0, 1, 11, 13], 2], [2, 2, 4, 4])
        np.testing.assert_allclose(labels[0, labels[0, :, 1] > 0, 0], 0.2)
        changed = raw.copy()
        changed[:, :, 12][score] = 700
        _, masked, _, _ = apply_mask(changed, valid, meta)
        np.testing.assert_array_equal(
            encode(composite(x[:, CORE])), encode(composite(masked[:, CORE]))
        )

    def test_one_sided_grid_bounds(self):
        valid = np.array([0, 1, 0, 1, 0], bool)[:, None, None]
        left, right = time_bounds(valid, axis=0, select=[0, 2, 4])
        np.testing.assert_array_equal(left.ravel(), [-1, 1, 3])
        np.testing.assert_array_equal(right.ravel(), [1, 3, 5])

    def test_stress_trials_hide_same_targets(self):
        raw = np.full((1, 91, 25, 2), 200, dtype="i2")
        data = apply_mask(raw, raw >= 0, np.zeros((1, 3)))
        center, labels, _ = targets(*data, stress="center")
        outage, other, _ = targets(*data, stress=30)
        np.testing.assert_array_equal(labels, other)
        self.assertEqual(labels[:, :, 1].sum(), 30)
        self.assertTrue((labels[:, :30, 2] == 30).all())
        self.assertTrue((center[:, 30:60, 12] < 0).all())
        self.assertTrue((center[:, 30:60, 13] >= 0).all())
        self.assertTrue((outage[:, 30:60] < 0).all())


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(7)
        self.raw = torch.full((2, 91, 25, 2), -1, dtype=torch.int16)
        self.raw[:, :, 12] = 200
        self.raw[:, 42:50, 12] = -1
        self.base = torch.full((2, 31, 3), 0.2)

    def test_neighbour_gate(self):
        net = model_for("IF_2_5_31").eval()
        with torch.no_grad():
            # The initial residual head is zero. No usable neighbour means no change.
            torch.testing.assert_close(net(self.raw, self.base), self.base[:, :, 2])
            self.raw[:, :, 13] = 200
            self.raw[:, 42:50, 13] = 300
            output = net(self.raw, self.base)
            torch.testing.assert_close(output[:, 12:20], torch.full((2, 8), 0.21))

    def test_backbones_and_windows(self):
        for tag in ("IF_1_0_31", "IF_2_5_61", "IF_3_0_91", "IF_4_0_31", "T1_2_5_31"):
            with self.subTest(tag=tag):
                net = model_for(tag)
                out = net(self.raw, self.base)
                self.assertEqual(out.shape, (2, 31))
                self.assertTrue(torch.isfinite(out).all())
                out.mean().backward()
                grads = [p.grad for p in net.parameters() if p.grad is not None]
                self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))

    def test_reconstruction_preserves_observed_and_requires_five_anchors(self):
        x = np.full((2, 31, 25), np.nan, dtype="f")
        x[0, :4, 12] = 0.3
        x[1, :5, 12] = 0.2
        filled = reconstruct(x, [Blend().eval()])
        np.testing.assert_array_equal(filled[0], x[0, :, 12])
        np.testing.assert_array_equal(filled[1, :5], x[1, :5, 12])
        self.assertTrue(np.isfinite(filled[1]).all())

    def test_checkpoint_and_daily_inference(self):
        tag = "IF_2_5_31"
        net = model_for(tag).eval()
        mlp = Blend().eval()
        core = self.raw[:, CORE].numpy()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            torch.save({"state_dict": mlp.state_dict()}, folder / "blend_1.pt")
            torch.save(net.state_dict(), folder / f"{tag}_1.pt")
            models = load_blends(folder, [1])
            reloaded = stored(tag, 1, folder=folder, device="cpu")
        value, baseline = forecast([reloaded], models, core)
        expected = prior_batch(core, [mlp])
        np.testing.assert_allclose(baseline, expected[:, :, 2].numpy())
        np.testing.assert_allclose(value, net(self.raw, expected).detach().numpy())
        with self.assertRaises(ValueError):
            forecast([model_for("IF_2_5_61")], models, core)

    def test_entry_points_import_independently(self):
        code = """
import sys
sys.path.insert(0,sys.argv[1])
import fy3c_b2_daily
assert not {'fy3c_ab_train','fy3c_ab_score','fy3c_neighbor_weights'} & sys.modules.keys()
import fy3c_ab_train,fy3c_ab_score,fy3c_neighbor_weights
assert not {'fy3c_ab_base','train_fy3c_scale','train_fy3c_strategy','fy3c_benchmark_models',
            'run_fy3c_saits_pilot','fy3c.models.cnn','official_t1.model'} & sys.modules.keys()
"""
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    code,
                    str(Path(__file__).resolve().parents[1] / "scripts" / "reconstruction"),
                ],
                cwd=tmp,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                check=True,
            )


if __name__ == "__main__":
    unittest.main()
