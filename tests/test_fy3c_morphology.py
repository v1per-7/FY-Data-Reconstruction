import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/quality"))
HAS_SCIPY=importlib.util.find_spec("scipy") is not None
if HAS_SCIPY:
    from analyze_fy3c_missing_morphology import component_statistics, gap_histograms


@unittest.skipUnless(HAS_SCIPY,"Morphology checks use the general project Python with SciPy")
class MorphologyChecks(unittest.TestCase):
    def test_geometry_classes_and_pixel_conservation(self):
        field=np.zeros((40,60),bool)
        field[1,1]=True
        field[5,2:18]=True
        field[15:19,2:6]=True
        field[25:35,30:40]=True
        labels,kinds,counts=component_statistics(field,50)
        self.assertEqual(counts[:,0].tolist(),[1,1,1,1])
        self.assertEqual(int(counts[:,1].sum()),int(field.sum()))
        self.assertEqual(kinds[labels[1,1]],1)
        self.assertEqual(kinds[labels[5,8]],2)

    def test_boundary_censored_gaps_are_separate(self):
        valid=np.array([0,0,1,0,1,0,0],bool).reshape(7,1,1)
        hist=gap_histograms(valid,np.ones((1,1),bool))
        self.assertEqual(hist[0,1],1)
        self.assertEqual(hist[1,2],2)
        self.assertEqual(int((hist*np.arange(8)).sum()),5)

    def test_diagonal_is_eight_connected(self):
        field=np.eye(6,dtype=bool)
        labels,kinds,counts=component_statistics(field,50)
        self.assertEqual(counts[:,0].sum(),1)
        self.assertEqual(kinds[labels[1,1]],2)


if __name__=="__main__":
    unittest.main()
