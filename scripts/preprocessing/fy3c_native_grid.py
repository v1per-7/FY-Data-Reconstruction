"""Reconstruct FY-3C cylindrical equal-area grid from its HDF corner centers.

HDF declares EASE-Grid, ±30° standard parallels, 25 km, 586x1383 and
corner centers ±179.8698°, ±85.3123°. EPSG:3410 (sphere R=6371228 m)
reproduces the ~25067.525 m spacing and land boundary. This is a metadata-
and-coastline-validated reconstruction, not an independently obtained official
per-pixel geolocation table. Do not substitute EPSG:6933 or linear latitude.
"""
from dataclasses import dataclass
import numpy as np
from pyproj import CRS, Transformer


def _number(attrs, key):
    return float(np.asarray(attrs[key]).reshape(-1)[0])


@dataclass
class NativeGrid:
    width: int
    height: int
    x_edges: np.ndarray
    y_edges: np.ndarray
    lon_edges: np.ndarray
    lat_edges: np.ndarray

    @property
    def lon(self):
        return (self.lon_edges[:-1] + self.lon_edges[1:]) / 2

    @property
    def lat(self):
        y = (self.y_edges[:-1] + self.y_edges[1:]) / 2
        return inverse().transform(np.zeros_like(y), y)[1]


def inverse():
    return Transformer.from_crs(3410, 4326, always_xy=True)


def grid_from_attrs(attrs, shape):
    projection = attrs.get("Projection Type", b"")
    if isinstance(projection, bytes):
        projection = projection.decode()
    if "EASE" not in str(projection).upper():
        raise ValueError("FY-3C 文件未声明 EASE-Grid")
    if not np.isclose(abs(_number(attrs, "Standard Projection Latitude1")), 30):
        raise ValueError("未支持的 EASE 标准纬线")
    h, w = shape
    forward = Transformer.from_crs(4326, 3410, always_xy=True)
    x0 = forward.transform(_number(attrs, "Left-Top X"), 0)[0]
    x1 = forward.transform(_number(attrs, "Right-Top X"), 0)[0]
    y0 = forward.transform(0, _number(attrs, "Left-Top Y"))[1]
    y1 = forward.transform(0, _number(attrs, "Left-Bottom Y"))[1]
    dx, dy = (x1 - x0) / (w - 1), (y0 - y1) / (h - 1)
    if not (np.isclose(dx, 25067.525, atol=.1, rtol=0)
            and np.isclose(dy, 25067.525, atol=.1, rtol=0)):
        raise ValueError(f"FY EASE 网格步长不符合已核验定义：{dx}, {dy}")
    xe = x0 + (np.arange(w + 1) - .5) * dx
    ye = y0 - (np.arange(h + 1) - .5) * dy
    # Do not normalize these edge longitudes: +180 must not become -180.
    radius = CRS(3410).ellipsoid.semi_major_metre
    le = np.rad2deg(xe / (radius * np.cos(np.pi / 6)))
    la = inverse().transform(np.zeros_like(ye), ye)[1]
    return NativeGrid(w, h, xe, ye, le, la)


def geographic_grid(metadata):
    xe = metadata["left"] + np.arange(metadata["width"] + 1) * metadata["dx"]
    ye = metadata["top"] - np.arange(metadata["height"] + 1) * metadata["dy"]
    return xe, ye


def geographic_indices(lon, lat, metadata):
    lon = np.asarray(lon, dtype=float)
    shifted = lon + 360 * np.ceil((metadata["left"] - lon) / 360)
    rows = np.floor((metadata["top"] - np.asarray(lat)) / metadata["dy"]).astype(int)
    cols = np.floor((shifted - metadata["left"]) / metadata["dx"]).astype(int)
    return rows, cols


def latitude_area_primitive(lat):
    """WGS84 area per radian of longitude, from equator to a parallel (km²)."""
    a = 6378137.0
    e2 = 6.6943799901413165e-3
    e = np.sqrt(e2)
    u = np.sin(np.deg2rad(lat))
    integral = .5 * (u / (1 - e2 * u * u) + np.arctanh(e * u) / e)
    return a * a * (1 - e2) * integral / 1e6


def cell_area_rows(lon_edges, lat_edges):
    """Exact WGS84 ellipsoid area between meridians and parallels, per cell."""
    widths = np.deg2rad(np.diff(lon_edges))
    if not np.allclose(widths, widths[0]):
        raise ValueError("要求均匀经度分辨率")
    return np.abs(np.diff(latitude_area_primitive(lat_edges))) * widths[0]
