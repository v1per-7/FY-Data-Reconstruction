"""FY-3D/MWRI 全球逐日土壤湿度（FY3D_MWRI_L2L3_VSM_DAILY_merged）读取与取值工具。

数据事实（由文件头实测，2985 个 TIFF 抽样 41 个完全一致）：
  网格      1383 列 x 586 行，WGS84 等经纬度，GeoTIFF PixelIsArea
            与同形状的 FY-3C EASE-Grid 不是同一地理网格，不能直接逐像元比较。
  像元      0.2601154 deg(经) x 0.2911683 deg(纬)，约 29 x 32 km
  左上角    lon = -179.8698, lat = 85.3123（ModelTiepoint，像素角点）
  数据类型  Int16，无压缩，单波段
  无效值    -999
  数值      0-500 的整数，物理量 = 原始值 x 0.001，即体积含水量 cm³/cm³（0-0.5）
            文件头无 scale/offset 标签，该比例因子由取值分布与季节/干湿合理性推定，
            正式使用前建议向提供方（李贵才 ligc@cma.cn）核实。

用法：
  python fy3d_vsm_tif_reader.py info
  python fy3d_vsm_tif_reader.py point  --date 20240701 --lat 30.67 --lon 104.07
  python fy3d_vsm_tif_reader.py series --lat 30.67 --lon 104.07 --start 20240101 --end 20241231 --step 7
"""

import argparse
import datetime as dt
import math
import os
import struct
import sys

ROOT = r"D:\风云数据\FY3D_MWRI_L2L3_VSM_DAILY_merged"
NAME = "FY3D_MWRI_L3_MSM_NULL_GLL_{d}000000_{d}235959_025KM_POAD_X_Global_X.tif"

WIDTH, HEIGHT = 1383, 586
LON0, LAT0 = -179.8698, 85.3123
DX, DY = 0.26011540130151845, 0.2911682593856655
NODATA = -999
SCALE = 0.001          # 原始值 -> cm³/cm³，尚待产品说明确认


# ---------------------------------------------------------------- 文件定位
def day_path(date):
    """date: 'YYYYMMDD' 或 datetime.date，返回当日 TIFF 路径（不存在返回 None）。"""
    d = date if isinstance(date, str) else date.strftime("%Y%m%d")
    p = os.path.join(ROOT, d[:4], NAME.format(d=d))
    return p if os.path.exists(p) else None


# ---------------------------------------------------------------- TIFF 解析
def read_tiff(path):
    """返回 (tags, data)。仅支持本产品用到的经典 TIFF（无压缩 Int16 单波段）。"""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] not in (b"II", b"MM") or struct.unpack("<H" if data[:2] == b"II" else ">H", data[2:4])[0] != 42:
        raise ValueError("不是有效的经典 TIFF：%s" % path)
    e = "<" if data[:2] == b"II" else ">"
    ifd = struct.unpack(e + "I", data[4:8])[0]
    tags = {}
    while ifd:
        n = struct.unpack(e + "H", data[ifd:ifd + 2])[0]
        for i in range(n):
            p = ifd + 2 + i * 12
            tag, typ, cnt = struct.unpack(e + "HHI", data[p:p + 8])
            size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}.get(typ, 1) * cnt
            raw = data[p + 8:p + 8 + size] if size <= 4 else data[struct.unpack(e + "I", data[p + 8:p + 12])[0]:][:size]
            if typ == 2:
                tags[tag] = raw.rstrip(b"\x00").decode("utf-8", "replace")
            elif typ == 5:
                v = struct.unpack(e + "I" * (2 * cnt), raw)
                tags[tag] = [v[k] / v[k + 1] if v[k + 1] else 0.0 for k in range(0, len(v), 2)]
            else:
                fmt = {1: "B", 3: "H", 4: "I", 8: "h", 9: "i", 11: "f", 12: "d"}.get(typ, "B")
                tags[tag] = list(struct.unpack(e + fmt * cnt, raw))
        ifd = struct.unpack(e + "I", data[ifd + 2 + n * 12:ifd + 6 + n * 12])[0]
    return tags, data, e


def grid_metadata(tags):
    """Read the actual geographic pixel *edges* from GeoTIFF, not HDF corners.

    The product uses a north-up PixelIsArea raster. Reject unsupported geometry
    instead of silently assigning the global constants to another raster.
    """
    keys = tags.get(34735, [])
    geokeys = {keys[i]: keys[i + 3] for i in range(4, len(keys), 4)
               if keys[i + 1] == 0 and keys[i + 2] == 1}
    if geokeys.get(1024) != 2 or geokeys.get(2048) != 4326:
        raise ValueError("本读取器要求 GeoTIFF GeographicType=EPSG:4326")
    if geokeys.get(1025) != 1 or 34264 in tags:
        raise ValueError("仅支持 north-up PixelIsArea + scale/tiepoint 网格")
    sx, sy = tags[33550][:2]
    i, j, _, x, y, _ = tags[33922][:6]
    if sx <= 0 or sy <= 0:
        raise ValueError("像元分辨率必须为正")
    width, height = int(tags[256][0]), int(tags[257][0])
    left, top = x - i * sx, y + j * sy
    return dict(width=width, height=height, left=left, top=top,
                right=left + width * sx, bottom=top - height * sy,
                dx=sx, dy=sy, crs="EPSG:4326", pixel_is_area=True,
                nodata=int(float(tags.get(42113, NODATA))))


def read_raster(path):
    """Return (raw ndarray, actual metadata) for an uncompressed Int16 raster."""
    import numpy as np
    tags, data, endian = read_tiff(path)
    if (tags[259][0], tags[258][0], tags.get(277, [1])[0],
            tags.get(339, [1])[0]) != (1, 16, 1, 2):
        raise ValueError("仅支持无压缩 Int16 单波段 TIFF")
    grid = grid_metadata(tags)
    chunks = [np.frombuffer(data, dtype=endian + "i2", count=n // 2, offset=o)
              for o, n in zip(tags[273], tags[279])]
    raw = np.concatenate(chunks)
    if raw.size != grid["height"] * grid["width"]:
        raise ValueError("像元数量与 TIFF 宽高不匹配")
    return raw.reshape(grid["height"], grid["width"]), grid


def read_day(date):
    """读取一日栅格，返回 raw 值列表（行优先，长度 WIDTH*HEIGHT）。"""
    path = day_path(date)
    if path is None:
        raise FileNotFoundError("该日期无文件：%s" % date)
    raw, grid = read_raster(path)
    if (grid["width"], grid["height"]) != (WIDTH, HEIGHT):
        raise ValueError("当前 point/series 接口只支持已核对的产品网格")
    if not all(math.isclose(grid[key], value, abs_tol=1e-8, rel_tol=0)
               for key, value in (("left", LON0), ("top", LAT0),
                                  ("dx", DX), ("dy", DY))):
        raise ValueError("point/series 网格定位与已核对定义不一致")
    return raw.ravel().tolist()


# ---------------------------------------------------------------- 坐标换算
def lonlat_to_rc(lat, lon):
    """经纬度 -> (row, col)；超界抛异常。"""
    if not (-90 <= lat <= 90):
        raise ValueError("纬度超界")
    lon = ((lon + 180.0) % 360.0) - 180.0
    # TIFF spans slightly past +180; choose an equivalent longitude *inside*
    # its interval. int() incorrectly mapped just-outside points to pixel 0.
    lon += 360.0 * math.ceil((LON0 - lon) / 360.0)
    r = math.floor((LAT0 - lat) / DY)
    c = math.floor((lon - LON0) / DX)
    if not (0 <= r < HEIGHT and 0 <= c < WIDTH):
        raise ValueError("点落在网格外：lat=%s lon=%s" % (lat, lon))
    return r, c


def rc_to_lonlat(r, c):
    """网格 (row, col) 的像元中心经纬度。"""
    if not (0 <= r < HEIGHT and 0 <= c < WIDTH):
        raise ValueError("行列号超界")
    lon = LON0 + (c + 0.5) * DX
    return LAT0 - (r + 0.5) * DY, (lon + 180) % 360 - 180


def to_vsm(raw):
    """原始整数 -> 体积含水量 cm³/cm³（比例因子待确认）；无效值返回 None。"""
    return None if raw == NODATA else raw * SCALE


# ---------------------------------------------------------------- 取值
def sample(px, lat, lon, search_radius=0, max_dist_km=None):
    """取某点 VSM。

    search_radius=0 只取所在像元；>0 时在半径内找距离最近的有效像元。
    返回 dict：raw / vsm / row / col / lat_px / lon_px / dist_km / exact
    """
    r, c = lonlat_to_rc(lat, lon)
    raw = px[r * WIDTH + c]
    if raw != NODATA:
        lat_px, lon_px = rc_to_lonlat(r, c)
        distance = 111.32 * math.hypot(lat_px - lat,
                        ((lon_px - lon + 180) % 360 - 180) * math.cos(math.radians(lat)))
        return dict(raw=raw, vsm=to_vsm(raw), row=r, col=c,
                    dist_km=round(distance, 1), exact=True,
                    lat_px=lat_px, lon_px=lon_px)
    best = None
    for rad in range(1, search_radius + 1):
        for dr in range(-rad, rad + 1):
            for dc in (-rad, rad):
                for rr, cc in ((r + dr, c + dc), (r + dc, c + dr)):
                    if 0 <= rr < HEIGHT and 0 <= cc < WIDTH and px[rr * WIDTH + cc] != NODATA:
                        dy_km = (rr - r) * DY * 111.32
                        dx_km = (cc - c) * DX * 111.32 * math.cos(math.radians(lat))
                        d = math.hypot(dy_km, dx_km)
                        if best is None or d < best[0]:
                            best = (d, px[rr * WIDTH + cc], rr, cc)
        if best and (max_dist_km is None or best[0] <= max_dist_km):
            break
    if best is None or (max_dist_km is not None and best[0] > max_dist_km):
        return dict(raw=NODATA, vsm=None, row=r, col=c, dist_km=None, exact=False,
                    lat_px=None, lon_px=None)
    d, v, rr, cc = best
    lat_px, lon_px = rc_to_lonlat(rr, cc)
    return dict(raw=v, vsm=to_vsm(v), row=rr, col=cc, dist_km=round(d, 1), exact=False,
                lat_px=round(lat_px, 3), lon_px=round(lon_px, 3))


def stats(px):
    """全图有效像元统计。"""
    good = [v for v in px if v != NODATA]
    if not good:
        return dict(valid=0)
    s = sorted(good)
    n = len(s)
    return dict(total=len(px), valid=n, valid_pct=round(100.0 * n / len(px), 2),
                min=s[0], max=s[-1], mean=round(sum(s) / n, 1),
                p05=s[int(0.05 * n)], median=s[n // 2], p95=s[int(0.95 * n)])


# ---------------------------------------------------------------- CLI
def _dates(start, end, step):
    d = dt.date(int(start[:4]), int(start[4:6]), int(start[6:8]))
    e = dt.date(int(end[:4]), int(end[4:6]), int(end[6:8]))
    while d <= e:
        yield d
        d += dt.timedelta(days=step)


def main():
    ap = argparse.ArgumentParser(description="FY-3D 逐日 VSM TIFF 读取/取值")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="打印网格与取值统计")

    p1 = sub.add_parser("point", help="单点单日取值")
    p1.add_argument("--date", required=True)
    p1.add_argument("--lat", type=float, required=True)
    p1.add_argument("--lon", type=float, required=True)
    p1.add_argument("--search", type=int, default=0, help="缺测时向外搜索的像元半径")

    p2 = sub.add_parser("series", help="单点多日序列")
    p2.add_argument("--lat", type=float, required=True)
    p2.add_argument("--lon", type=float, required=True)
    p2.add_argument("--start", required=True)
    p2.add_argument("--end", required=True)
    p2.add_argument("--step", type=int, default=1)
    p2.add_argument("--search", type=int, default=0)

    a = ap.parse_args()

    if a.cmd == "info":
        path = day_path("20240101")
        tags, data, e = read_tiff(path)
        print("文件      %s" % os.path.basename(path))
        print("栅格      %d x %d, %d bit, 压缩=%d, 无效值=%s"
              % (tags[256][0], tags[257][0], tags[258][0], tags[259][0],
                 tags.get(42113, ["?"])[0] if isinstance(tags.get(42113), list) else tags.get(42113)))
        print("像元      %.6f x %.6f deg" % (tags[33550][0], tags[33550][1]))
        print("左上角    (%.4f, %.4f)" % (tags[33922][3], tags[33922][4]))
        s = stats(read_day("20240101"))
        print("2024-01-01 有效像元 %d / %d (%.2f%%)，取值 %d-%d，中位数 %d"
              % (s["valid"], s["total"], s["valid_pct"], s["min"], s["max"], s["median"]))
        return

    if a.cmd == "point":
        px = read_day(a.date)
        r = sample(px, a.lat, a.lon, a.search)
        if r["vsm"] is None:
            print("%s (%.2f, %.2f): 缺测，搜索半径 %d 像元内无有效值"
                  % (a.date, a.lat, a.lon, a.search))
        else:
            print("%s (%.2f, %.2f): raw=%d  VSM=%.3f cm3/cm3  (%s，距离 %.1f km)"
                  % (a.date, a.lat, a.lon, r["raw"], r["vsm"],
                     "本像元" if r["exact"] else "最近有效像元 %.2f,%.2f" % (r["lat_px"], r["lon_px"]),
                     r["dist_km"]))
        return

    if a.cmd == "series":
        print("%-10s %8s %10s %s" % ("date", "raw", "VSM", "note"))
        for d in _dates(a.start, a.end, a.step):
            ds = d.strftime("%Y%m%d")
            if day_path(ds) is None:
                print("%-10s %8s %10s 无文件" % (ds, "-", "-"))
                continue
            r = sample(read_day(ds), a.lat, a.lon, a.search)
            if r["vsm"] is None:
                print("%-10s %8s %10s 缺测" % (ds, "-", "-"))
            else:
                print("%-10s %8d %10.3f %s" % (ds, r["raw"], r["vsm"],
                                               "本像元" if r["exact"] else "偏移 %.0f km" % r["dist_km"]))


if __name__ == "__main__":
    sys.exit(main())
