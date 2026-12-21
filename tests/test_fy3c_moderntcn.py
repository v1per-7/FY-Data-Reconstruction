"""Mask/label isolation and executable upstream architecture checks (CPU)."""
import json
import hashlib
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/reconstruction'))
from fy3c_moderntcn_training import ModernTCNPilot, ModernTCNAdapter, architecture
from run_fy3c_moderntcn_baseline import validate_data
from report_fy3c_moderntcn_baseline import paired_pixel_bootstrap


class ModernTCNChecks(unittest.TestCase):
    def test_pinned_source_integrity(self):
        p=ROOT/'scripts/reconstruction/official_moderntcn'
        meta=json.loads((p/'source_manifest.json').read_text())
        for f in meta['files']:
            self.assertEqual(hashlib.sha256((p/f['local_path']).read_bytes()).hexdigest(),f['local_sha256'])

    def test_both_windows_preserve_observations_and_do_not_read_hidden_truth(self):
        torch.set_num_threads(2)
        for steps in (31,61):
            with tempfile.TemporaryDirectory() as temp:
                model=ModernTCNPilot(n_steps=steps,saving_path=Path(temp)/'checkpoints',seed=1,device='cpu')
                truth=np.linspace(-1,1,4*steps,dtype=np.float32).reshape(4,steps,1)
                x=truth.copy();x[:,10:18]=np.nan;x[:,3]=np.nan
                inputs=model._inputs(x,truth)
                model.net.eval()
                with torch.no_grad():
                    pred,recon=model.net.impute(inputs)
                    inp2=model._inputs(x,truth*100)
                    second,_=model.net.impute(inp2)
                torch.testing.assert_close(pred,second,rtol=0,atol=0)
                visible=inputs['missing_mask'].bool()
                torch.testing.assert_close(pred[visible],inputs['X'][visible],rtol=0,atol=0)
                hidden=inputs['indicating_mask'].bool()
                results=model.net(inputs)
                expected=(recon[hidden]-inputs['X_holdout'][hidden]).square().mean()
                torch.testing.assert_close(results['imputation_loss'],expected)
                results['imputation_loss'].backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.net.parameters() if p.grad is not None))
                self.assertEqual(tuple(pred.shape),tuple(truth.shape))

    def test_natural_missing_values_are_not_supervision(self):
        with tempfile.TemporaryDirectory() as temp:
            model=ModernTCNPilot(n_steps=31,saving_path=Path(temp)/'checkpoints',seed=8,device='cpu')
            truth=np.ones((4,31,1),np.float32);truth[:,0:10]=np.nan
            x=truth.copy();x[:,15]=np.nan
            inputs=model._inputs(x,truth)
            self.assertEqual(int(inputs['indicating_mask'].sum()),4)
            self.assertEqual(int(inputs['missing_mask'].sum()),80)
            with self.assertRaises(ValueError):
                model.net.impute(model._inputs(np.full_like(x,np.nan),truth))

    def test_fixed_cached_cohort_and_split(self):
        p=ROOT/'archive/01_早期模型实验/fy3c_saits_comparison/run_20261102_v1/prepared_data.npz'
        with np.load(p) as f:data={k:f[k] for k in f.files}
        self.assertTrue(validate_data(data)['cross_year_context_verified'])
        data['extended_2018'][0,15,0]=999
        with self.assertRaises(AssertionError):validate_data(data)

    def test_paired_uncertainty_is_zero_for_identical_methods(self):
        truth=np.linspace(0.,.4,12)
        pred=np.stack([truth+.01,truth-.02,truth+.03])
        result=paired_pixel_bootstrap(pred,pred,truth,np.repeat(np.arange(4),3))
        self.assertEqual(result['rmse_difference'],0.)
        self.assertEqual(result['ci95_lower'],0.)
        self.assertEqual(result['ci95_upper'],0.)


if __name__=='__main__':unittest.main()
