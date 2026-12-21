"""Scientific checks for optimized EH and conservative aggregation."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/reconstruction'))
from eh_gapfill_core import EHConfig, fill_spatial, fill_temporal_nearest
from fy3c_eh_compute import spatial_queries, scene_sdi, nearest_stage, linear_queries
from fy3c_eh_data import edge_overlap


class ExperimentChecks(unittest.TestCase):
    def test_compiled_formula_agrees_with_readable_core(self):
        rng=np.random.default_rng(70)
        fy=rng.uniform(.1,.4,(5,7,8))
        fy[rng.random(fy.shape)<.4]=np.nan
        era=rng.uniform(.1,.4,fy.shape)
        regions=np.zeros(56,np.int16)
        a,b=np.ones(24),np.zeros(24)
        refs=np.array([-1,1],np.int64)
        st,se=scene_sdi(fy.reshape(5,-1),era.reshape(5,-1),regions,a,b,refs)
        result,flags=spatial_queries(fy.reshape(5,-1),era.reshape(5,-1),regions,a,b,
                                    np.arange(56),7,8,refs,st,se,np.array([3,5]),.01,True)
        for t in range(5):
            indices=[t+int(v) for v in refs if 0<=t+v<5]
            reference=np.concatenate((fy[indices],era[t:t+1]))
            expected=fill_spatial(fy[t],reference,EHConfig(window_sizes=(3,5),similarity_offset=.01))
            np.testing.assert_allclose(result[t].reshape(7,8),expected.vsm,rtol=2e-7,atol=2e-8,equal_nan=True)
            np.testing.assert_array_equal(flags[t].reshape(7,8),expected.source_flag)

    def test_nearest_fallback_does_not_recursively_extend_distance_cap(self):
        values=np.array([[.2],[np.nan],[np.nan],[np.nan],[np.nan],[.4]],np.float32)
        flags=np.where(np.isfinite(values),1,0).astype(np.uint8)
        result,actual_flags=nearest_stage(values,flags,1)
        expected,expected_flags=fill_temporal_nearest(values,np.arange(6),max_distance_days=1)
        np.testing.assert_allclose(result,expected,equal_nan=True)
        np.testing.assert_array_equal(actual_flags,expected_flags)

    def test_linear_uses_bracketing_values_not_an_unknown_truth(self):
        values=np.array([[.2],[np.nan],[np.nan],[.5]],np.float32)
        result,_=linear_queries(values,np.array([0]),31)
        np.testing.assert_allclose(result[:,0],[.2,.3,.4,.5],atol=1e-7)

    def test_area_intersections_conserve_integrals(self):
        weights=edge_overlap(np.array([0.,1.5,3.]),np.array([0.,1.,2.,3.]))
        totals=weights@np.array([1.,2.,4.])
        np.testing.assert_allclose(totals,[2.,5.])
        self.assertAlmostEqual(totals.sum(),7.)


if __name__=='__main__': unittest.main()
