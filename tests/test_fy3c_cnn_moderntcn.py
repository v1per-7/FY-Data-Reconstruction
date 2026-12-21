import sys
from pathlib import Path
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/reconstruction"))
from run_fy3c_cnn_moderntcn import (
    CNNModernTCN, MixedChannelModel, training_masks, evaluation_input,
    tensor_input, baselines, errors, SCENES,
)


class MixedSpatialChecks(unittest.TestCase):
    def test_masks_have_only_observed_targets_and_retain_natural_gaps(self):
        truth=np.ones((100,31,9),np.float32)
        truth[:,5:8,4]=np.nan
        x,hidden,modes=training_masks(truth,np.random.default_rng(1),[.1,.2,.5,.2],[1,7,14,21],[.1,.2,.3,.4])
        self.assertTrue(hidden.any())
        self.assertTrue(np.isfinite(truth[:,:,4][hidden]).all())
        self.assertTrue(np.isnan(x[:,:,4][hidden]).all())
        self.assertTrue(np.isnan(x[:,5:8,4]).all())
        self.assertEqual(len(set(modes)),4)

    def test_evaluation_scenes_have_identical_center_targets(self):
        patch=np.ones((4,31,9),np.float32)
        patch[:,10,4]=np.nan
        random=np.zeros((4,31),bool);random[:,15]=True
        for first,second in (("center_random","patch_random"),("center_gap7","patch_gap7"),("patch_gap7","stripe_gap7")):
            a,ah=evaluation_input(patch,random,first)
            b,bh=evaluation_input(patch,random,second)
            np.testing.assert_array_equal(ah,bh)
            np.testing.assert_equal(a[:,:,4],b[:,:,4])
        x,hide=evaluation_input(patch,random,"patch_gap7")
        self.assertTrue(np.isnan(x[:,12:19,:]).all())
        self.assertTrue(np.isfinite(patch[:,:,4][hide]).all())

    def test_hidden_values_cannot_leak_through_encoder(self):
        torch.set_num_threads(2)
        values=torch.randn(3,31,9)
        visible=torch.ones_like(values,dtype=torch.bool)
        visible[:,8:20,:]=False
        changed=values.clone();changed[~visible]=10000
        for cls in (CNNModernTCN,MixedChannelModel):
            model=cls().eval()
            with torch.no_grad():
                a=model(values,visible);b=model(changed,visible)
            torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_empty_patch_finite_output_and_gradients(self):
        torch.set_num_threads(2)
        for cls in (CNNModernTCN,MixedChannelModel):
            model=cls()
            values=torch.zeros(2,31,9)
            visible=torch.zeros_like(values,dtype=torch.bool)
            out=model(values,visible)
            self.assertEqual(tuple(out.shape),(2,31))
            self.assertTrue(torch.isfinite(out).all())
            out.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_baseline_empty_context_uses_training_mean_not_labels(self):
        x=np.full((2,31,9),np.nan,np.float32)
        a,b,count,empty=baselines(x,.2)
        np.testing.assert_allclose(a,.2);np.testing.assert_allclose(b,.2)
        self.assertTrue(empty.all());self.assertTrue((count==0).all())

    def test_tensor_input_zeros_missing_positions(self):
        x=np.ones((2,31,9),np.float32);x[:,10]=np.nan
        v,m=tensor_input(x,.2,.1,"cpu")
        self.assertTrue((v[~m]==0).all())


if __name__=="__main__":
    unittest.main()
