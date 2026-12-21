"""Regression checks for actual coordinate geometry and coverage area accounting."""
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
from shapely.geometry import box

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/preprocessing'))
sys.path.insert(0,str(ROOT/'scripts/quality'))
import fy3d_vsm_tif_reader as reader
import fy3c_native_grid as grid
from compare_fy3d_fy3c_coverage import IntegrationGrid


class GridAndCoverageTests(unittest.TestCase):
    def test_geotiff_tiepoint_is_corner_not_center(self):
        tags={256:[3],257:[2],33550:[.5,.25,0],33922:[0,0,0,10,20,0],
              34735:[1,1,0,3,1024,0,1,2,1025,0,1,1,2048,0,1,4326],42113:'-999'}
        meta=reader.grid_metadata(tags)
        self.assertEqual((meta['left'],meta['top'],meta['right'],meta['bottom']),
                         (10,20,11.5,19.5))
        tags[34735][11]=2
        with self.assertRaises(ValueError):reader.grid_metadata(tags)

    def test_all_fy3d_centers_round_trip_and_edges_reject(self):
        for r in (0,1,292,585):
            for c in (0,1,691,1382):
                lat,lon=reader.rc_to_lonlat(r,c)
                self.assertEqual(reader.lonlat_to_rc(lat,lon),(r,c))
        # Previous int() truncation erroneously returned row zero here.
        with self.assertRaises(ValueError):reader.lonlat_to_rc(reader.LAT0+.001,0)
        with self.assertRaises(ValueError):reader.lonlat_to_rc(-reader.LAT0-.001,0)
        with self.assertRaises(ValueError):reader.lonlat_to_rc(0,-180)

    def test_hdf_ease_latitude_is_nonlinear(self):
        attrs={'Projection Type':b'EASE-Grid','Standard Projection Latitude1':[30],
               'Left-Top X':[-179.8698],'Right-Top X':[179.8698],
               'Left-Top Y':[85.3123],'Left-Bottom Y':[-85.3123]}
        g=grid.grid_from_attrs(attrs,(586,1383))
        self.assertAlmostEqual(g.lat[0],85.3123,places=5)
        self.assertAlmostEqual(g.lon[0],-179.8698,places=5)
        dlat=np.diff(g.lat)
        self.assertGreater(abs(dlat[0]),4*abs(dlat[292]))
        self.assertLess(np.max(abs(np.diff(g.x_edges)-25067.525)),.1)

    def test_wgs84_area_full_sphere_and_equator(self):
        surface=2*np.pi*(grid.latitude_area_primitive(90)-grid.latitude_area_primitive(-90))
        self.assertAlmostEqual(surface,510065621.724,delta=.01)
        bands=grid.cell_area_rows(np.array([0,1]),np.array([1,0,-1]))
        self.assertAlmostEqual(bands[0],bands[1],places=10)
        self.assertGreater(bands[0],12000)

    def test_geographic_mapping_does_not_treat_array_rows_as_equal_area(self):
        meta={'left':-180,'top':90,'dx':1,'dy':1,'width':360,'height':180}
        r,c=grid.geographic_indices(np.array([-179.5,179.5]),np.array([60.5,0.5]),meta)
        np.testing.assert_array_equal(r,[29,89]);np.testing.assert_array_equal(c,[0,359])

    def test_independent_land_area_and_overlap_partition(self):
        xe=np.array([-100000.,0,100000.]);ye=np.array([100000.,0,-100000.])
        lon=np.degrees(xe/(6371228*np.cos(np.pi/6)))
        lat=grid.inverse().transform(np.zeros(3),ye)[1]
        gc=grid.NativeGrid(2,2,xe,ye,lon,lat)
        gd={'left':-2.,'right':2.,'top':2.,'bottom':-2.,'dx':2.,'dy':2.,'width':2,'height':2}
        # C covers north half; D covers west half in its different native grid.
        vc=np.array([[True,True],[False,False]])
        vd=np.array([[True,False],[True,False]])
        with tempfile.TemporaryDirectory() as tmp:
            integration=IntegrationGrid(gc,gd,box(-10,-10,10,10),'synthetic',Path(tmp),4)
            result=integration.measure({'date':'synthetic','vc':vc,'v3':vd,'va':vc,'vd':vc,'gd':gd})
        total=result['land_km2']
        self.assertAlmostEqual(result['fy3c_km2']/total,.5)
        self.assertAlmostEqual(result['fy3d_km2']/total,.5)
        self.assertAlmostEqual(result['both_km2']/total,.25)
        self.assertAlmostEqual(result['fy3c_only_km2']/total,.25)
        self.assertAlmostEqual(result['fy3d_only_km2']/total,.25)
        self.assertAlmostEqual(result['net_gain_km2'],0,places=7)


if __name__=='__main__':unittest.main()
