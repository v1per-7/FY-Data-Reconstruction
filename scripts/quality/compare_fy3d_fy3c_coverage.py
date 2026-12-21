"""Compare FY-3C EASE / FY-3D GLL daily coverage on independent land.

Same array shape does not mean identical geography. Statistics use a shared
fine grid, categorical validity sampling, Natural Earth land and WGS84 areas.
FY-3D output coverage is not a measure of actual observation or accuracy.

python scripts/quality/compare_fy3d_fy3c_coverage.py --dates 20180801,20190201,20190801,20191215 --fig archive/03_早期数据探索/fy3d_vs_fy3c_coverage/coverage_20180801.png --check-convergence
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import shapely
from shapely.ops import unary_union
from cartopy.io.shapereader import Reader, natural_earth

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))
from fy3d_vsm_tif_reader import read_raster
from fy3c_native_grid import (grid_from_attrs, geographic_grid, geographic_indices,
                              inverse, cell_area_rows)

PROJECT = Path(__file__).resolve().parents[2]
ROOT3D = Path(r"D:\风云数据\FY3D_MWRI_L2L3_VSM_DAILY_merged")
ROOT3C = Path(r"D:\风云数据\FY-3C_VSM")
DEFAULT_OUT = PROJECT / "archive/03_早期数据探索/fy3d_vs_fy3c_coverage"


def path_3d(d, root=ROOT3D):
    return Path(root) / d[:4] / f"FY3D_MWRI_L3_MSM_NULL_GLL_{d}000000_{d}235959_025KM_POAD_X_Global_X.tif"


def path_3c(d, root=ROOT3C):
    hits = sorted(Path(root).glob(f"*/FY3C_MWRIX_GBAL_L2_VSM_MLT_ESD_{d}_POAD_025KM_MS.HDF"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{d}: 要求唯一 FY-3C 文件，实际 {len(hits)}")
    return hits[0]


def decode(ds):
    raw = ds[:]
    fill = float(np.asarray(ds.attrs.get("FillValue", [-999])).reshape(-1)[0])
    limits = np.asarray(ds.attrs.get("valid_range", [])).reshape(-1)
    valid = np.isfinite(raw) & (raw != fill)
    if limits.size == 2:
        valid &= (raw >= limits[0]) & (raw <= limits[1])
    return raw, valid


def load_day(d, root3c=ROOT3C, root3d=ROOT3D):
    pc, pd = path_3c(d, root3c), path_3d(d, root3d)
    with h5py.File(pc) as f:
        a, va = decode(f["VSM_A"])
        _, vd = decode(f["VSM_D"])
        gc = grid_from_attrs(dict(f.attrs), a.shape)
    raw, gd = read_raster(pd)
    # TIFF supplies NoData but no formal valid_range. Do not invent one.
    v3 = np.isfinite(raw) & (raw != gd["nodata"])
    return dict(date=d, pc=str(pc), pd=str(pd), va=va, vd=vd, vc=va | vd,
                v3=v3, gc=gc, gd=gd,
                range3d=[int(raw[v3].min()), int(raw[v3].max())])


def load_land(path=None):
    p = Path(path) if path else Path(natural_earth("50m", "physical", "land"))
    geometry = unary_union(list(Reader(p).geometries()))
    shapely.prepare(geometry)
    digest = hashlib.sha256()
    for ext in (".shp", ".shx", ".dbf", ".prj"):
        q = p.with_suffix(ext)
        if q.exists():
            digest.update(q.read_bytes())
    return p, geometry, digest.hexdigest()


class IntegrationGrid:
    """Shared fine subcells; only source masks, never FY-3D-defined 'land'."""
    def __init__(self, gc, gd, geometry, land_hash, details, factor=4):
        if factor < 1:
            raise ValueError("subsamples 必须≥1")
        self.gc, self.gd, self.factor = gc, gd, factor
        xe = np.linspace(gc.x_edges[0], gc.x_edges[-1], gc.width * factor + 1)
        ye = np.linspace(gc.y_edges[0], gc.y_edges[-1], gc.height * factor + 1)
        lat_edges = inverse().transform(np.zeros_like(ye), ye)[1]
        self.lon_edges = np.linspace(gc.lon_edges[0], gc.lon_edges[-1], gc.width * factor + 1)
        clipped_lon = np.clip(self.lon_edges, gd["left"], gd["right"])
        self.longitude_fraction = np.diff(clipped_lon) / np.diff(self.lon_edges)
        self.lon = (clipped_lon[:-1] + clipped_lon[1:]) / 2
        ym = (ye[:-1] + ye[1:]) / 2
        self.lat = inverse().transform(np.zeros_like(ym), ym)[1]
        self.row3c = np.arange(len(self.lat)) // factor
        self.col3c = np.arange(len(self.lon)) // factor
        south = max(gc.lat_edges[-1], gd["bottom"])
        north = min(gc.lat_edges[0], gd["top"])
        clipped_lat = np.clip(lat_edges, south, north)
        partial = (lat_edges[:-1] > north) | (lat_edges[1:] < south)
        self.lat[partial] = (clipped_lat[:-1][partial] + clipped_lat[1:][partial]) / 2
        self.row3d, _ = geographic_indices(np.zeros_like(self.lat), self.lat, gd)
        _, self.col3d = geographic_indices(self.lon, np.zeros_like(self.lon), gd)
        self.area_row = cell_area_rows(self.lon_edges, clipped_lat)
        key = hashlib.sha256(("v2" + land_hash + str(factor) + repr(xe[[0,-1]].tolist())
                + repr(ye[[0,-1]].tolist()) + json.dumps(gd,sort_keys=True)).encode()).hexdigest()[:16]
        cache = details / f"land_subcells_{key}.npz"
        if cache.exists():
            with np.load(cache) as z:
                self.land = z["land"]
        else:
            self.land = np.zeros((len(self.lat), len(self.lon)), dtype=bool)
            for i in range(0, len(self.lat), 64):
                lon, lat = np.meshgrid((self.lon + 180) % 360 - 180, self.lat[i:i+64])
                self.land[i:i+64] = shapely.intersects_xy(geometry, lon, lat)
            np.savez_compressed(cache, land=self.land)
        self.latitude_range = [south, north]

    def measure(self, day):
        total = {k: 0.0 for k in ("land_km2", "fy3c_km2", "fy3d_km2", "both_km2",
                                 "fy3d_only_km2", "fy3c_only_km2", "asc_km2", "desc_km2")}
        for i in range(0, len(self.lat), 64):
            stop = min(i + 64, len(self.lat))
            rc, rd = self.row3c[i:stop], self.row3d[i:stop]
            weights = self.land[i:stop] * self.area_row[i:stop, None] * self.longitude_fraction[None,:]
            validrd = (rd >= 0) & (rd < day["gd"]["height"])
            v3 = day["v3"][np.clip(rd, 0, day["gd"]["height"]-1)[:,None],
                            np.clip(self.col3d,0,day["gd"]["width"]-1)[None,:]] & validrd[:,None]
            vc = day["vc"][rc[:,None], self.col3c[None,:]]
            masks = dict(fy3c=vc, fy3d=v3, both=vc & v3,
                         fy3d_only=v3 & ~vc, fy3c_only=vc & ~v3,
                         asc=day["va"][rc[:,None], self.col3c[None,:]],
                         desc=day["vd"][rc[:,None], self.col3c[None,:]])
            total["land_km2"] += float(weights.sum())
            for k, mask in masks.items():
                total[k + "_km2"] += float(weights[mask].sum())
        total["net_gain_km2"] = total["fy3d_km2"] - total["fy3c_km2"]
        total["relative_gain_pct"] = 100 * total["net_gain_km2"] / total["fy3c_km2"]
        for k in ("fy3c", "fy3d"):
            total[k + "_land_pct"] = 100 * total[k + "_km2"] / total["land_km2"]
        total["gain_percentage_points"] = 100 * total["net_gain_km2"] / total["land_km2"]
        for a,b in ((total["both_km2"]+total["fy3d_only_km2"],total["fy3d_km2"]),
                    (total["both_km2"]+total["fy3c_only_km2"],total["fy3c_km2"]),
                    (total["fy3d_only_km2"]-total["fy3c_only_km2"],total["net_gain_km2"])):
            np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-6)
        return dict(date=day["date"],**total,native_px_3c=int(day["vc"].sum()),native_px_3d=int(day["v3"].sum()))


def alignment_audit(day, geometry):
    gc, gd = day["gc"], day["gd"]
    ld, lad = geographic_grid(gd)
    lon_d, lat_d = (ld[:-1]+ld[1:])/2, (lad[:-1]+lad[1:])/2
    diagnostic = {}
    for name, mask in (("3c",day["vc"]),("3d",day["v3"])):
        for grid,lon,lat in (("ease",gc.lon,gc.lat),("gll",lon_d,lat_d)):
            xx,yy = np.meshgrid((lon+180)%360-180,lat)
            land = shapely.intersects_xy(geometry,xx,yy)
            diagnostic[f"{name}_on_{grid}_valid_center_on_land_pct"] = float(100*(land&mask).sum()/mask.sum())
    diagnostic.update(fy3c_crs="EPSG:3410 spherical cylindrical equal-area reconstruction",
                      fy3c_spacing_m=[float(np.diff(gc.x_edges)[0]),float(-np.diff(gc.y_edges)[0])],
                      fy3c_first_center=[float(gc.lon[0]),float(gc.lat[0])],
                      fy3d_first_center=[float(lon_d[0]),float(lat_d[0])],fy3d_geotiff=gd,
                      caveat="FY3C reconstructed from HDF EASE metadata/corner centers and checked against independent coastline; official per-pixel geolocation not independently obtained.")
    return diagnostic


def draw(day,result,geometry,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei"],"axes.unicode_minus":False})
    gc,gd=day["gc"],day["gd"];ld,lad=geographic_grid(gd)
    rr,cc=geographic_indices(gc.lon,gc.lat,gd)
    v3c=day["v3"][np.clip(rr,0,gd["height"]-1)[:,None],np.clip(cc,0,gd["width"]-1)[None,:]] & ((rr>=0)&(rr<gd["height"]))[:,None] & ((cc>=0)&(cc<gd["width"]))[None,:]
    xx,yy=np.meshgrid(gc.lon,gc.lat);land_c=shapely.intersects_xy(geometry,xx,yy)
    category=np.zeros(day["vc"].shape,dtype=np.uint8);category[land_c]=1
    category[land_c & day["vc"] & v3c]=2;category[land_c & ~day["vc"] & v3c]=3;category[land_c & day["vc"] & ~v3c]=4
    colors=["#EDF3F7","#FFFFFF","#777777","#D67F30","#23699B"];cmap=ListedColormap(colors)
    lines=[]
    for polygon in geometry.geoms if hasattr(geometry,"geoms") else [geometry]:
        lines.append(np.asarray(polygon.exterior.coords));lines.extend(np.asarray(r.coords) for r in polygon.interiors)
    fig,axs=plt.subplots(2,3,figsize=(18.6,10.2),constrained_layout=True);ax=axs.ravel()
    def coast(a):
        a.add_collection(LineCollection(lines,colors="#333333",linewidths=.3));a.set_facecolor(colors[0]);a.grid(alpha=.17);a.set_xlabel("经度");a.set_ylabel("纬度")
    for k,(lon,lat,valid,col,title) in enumerate([
        (gc.lon_edges,gc.lat_edges,day["vc"],"#23699B",f'FY-3C 两轨并集：{result["fy3c_km2"]/1e6:.2f} 百万 km²'),
        (ld,lad,day["v3"],"#D67F30",f'FY-3D 合并输出：{result["fy3d_km2"]/1e6:.2f} 百万 km²')]):
        ax[k].pcolormesh(lon,lat,np.ma.masked_where(~valid,valid),cmap=ListedColormap([col]),shading="flat",rasterized=True)
        coast(ax[k]);ax[k].set_xlim(-180,180);ax[k].set_ylim(-65,87);ax[k].set_title(title+"\n"+("EASE网格非线性纬度反算" if k==0 else "GeoTIFF真实边界；独立海岸线核验"),fontsize=11)
    for k,bounds,title in [(2,(-180,180,-65,87),"地理配准后覆盖差异（示图采样到3C中心）"),
                           (3,(95,140,5,52),"东亚：各自定位后叠加独立海岸线"),
                           (4,(68,108,5,36),"印度—中南半岛：局部不再拉伸切片")]:
        ax[k].pcolormesh(gc.lon_edges,gc.lat_edges,category,cmap=cmap,norm=BoundaryNorm(np.arange(-.5,5.5),5),shading="flat",rasterized=True)
        coast(ax[k]);ax[k].set_xlim(*bounds[:2]);ax[k].set_ylim(*bounds[2:]);ax[k].set_title(title,fontsize=11)
    legend=[Patch(facecolor=colors[i],edgecolor="#888888",label=t) for i,t in [(1,"均无有效值"),(2,"两者都有"),(3,"仅3D"),(4,"仅3C")]]
    ax[2].legend(handles=legend,loc="lower left",ncol=2,fontsize=8)
    vals=np.array([result["fy3c_km2"],result["fy3d_km2"]])/1e6
    bars=ax[5].bar(["3C两轨并集","3D合并输出"],vals,color=["#23699B","#D67F30"],width=.55)
    ax[5].bar_label(bars,labels=[f"{v:.2f}" for v in vals],padding=5);ax[5].set_ylim(0,max(vals)*1.48);ax[5].set_ylabel("有效陆地面积（百万 km²）");ax[5].grid(axis="y",alpha=.2)
    ax[5].set_title(f'净增加 {result["net_gain_km2"]/1e6:.2f} 百万 km²（+{result["relative_gain_pct"]:.1f}%）\n陆地覆盖 {result["fy3c_land_pct"]:.1f}% → {result["fy3d_land_pct"]:.1f}%（+{result["gain_percentage_points"]:.1f}百分点）',fontsize=11)
    ax[5].text(.04,.94,f'仅3D：{result["fy3d_only_km2"]/1e6:.2f}；仅3C：{result["fy3c_only_km2"]/1e6:.2f} 百万km²\n分母：共同纬度内独立陆地 {result["land_km2"]/1e6:.2f} 百万km²',transform=ax[5].transAxes,va="top",fontsize=9)
    fig.suptitle(f'FY-3D 与 FY-3C 地理配准及逐日陆地覆盖｜{day["date"]}\n3C为EASE等面积网格；3D为WGS84等经纬网格，同形状不等于同地理位置',fontsize=14)
    fig.supxlabel("面积：共同细网格采样 + Natural Earth 1:50m陆地 + WGS84面积权重；图中海岸线独立于产品。覆盖提高不代表精度提高。",fontsize=10)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=170);plt.close(fig)


def write_report(results,audit,factor,sensitivity,landpath,out):
    mean={k:float(np.mean([r[k] for r in results])) for k in results[0] if k!="date"};gain=mean["fy3d_km2"]-mean["fy3c_km2"]
    lines=["# FY-3D 与 FY-3C 逐日覆盖比较（修正地理定位）","",
           "3C为EASE球面圆柱等面积网格，3D为GeoTIFF WGS84等经纬度网格。相同行列数不能直接做并集/差集。","",
           "|日期|3C两轨并集（百万km²）|3D（百万km²）|净增加（百万km²）|相对增加|陆地覆盖变化（百分点）|",
           "|---|---:|---:|---:|---:|---:|"]
    for r in results:lines.append(f'|{r["date"]}|{r["fy3c_km2"]/1e6:.2f}|{r["fy3d_km2"]/1e6:.2f}|{r["net_gain_km2"]/1e6:.2f}|{r["relative_gain_pct"]:.1f}%|+{r["gain_percentage_points"]:.1f}|')
    lines += ["",f'以上{len(results)}个指定日期平均：3C {mean["fy3c_km2"]/1e6:.2f}、3D {mean["fy3d_km2"]/1e6:.2f}百万km²，增加{gain/1e6:.2f}百万km²，相对平均3C增加{100*gain/mean["fy3c_km2"]:.1f}%。这是指定日期样本结果，不是全年平均。',"",
        "## 修正与统计口径","",
        "- 3C按HDF的EASE-Grid、±30°标准纬线、四角中心，经EPSG:3410反算，推得约25067.525m间距，并以独立海岸线交叉核验。尚未取得独立官方逐像元定位表，结果属已核验重建坐标下的估计。",
        "- 3D按GeoTIFF PixelIsArea真实角点、分辨率与EPSG:4326定位；不擅自平移、翻转。TIFF实测分辨率不等于说明文件标称0.25°。",
        "- 原图将两种纬度网格视为同一网格，并把裁剪数组拉到指定经纬度范围，造成错位。现使用各自网格边界绘图，局部只改变视野。",
        f"- 统一在每个3C单元细分{factor}×{factor}子单元的共同积分网格上计算。按所在原像元有效性分类，不平滑湿度值；WGS84椭球纬圈面积权重，不再使用149百万km²的粗略陆地分母。",
        f'- 独立陆地：`{landpath}`。在两套产品经纬度范围交集中（纬度约±85.3123°，3D经度约±179.8698°），陆地约{mean["land_km2"]/1e6:.2f}百万km²，包含该范围的南极陆地，没有自动删除冰雪、冻土或沙漠。物理适用区比较需另行规定。',
        "- 3C非FillValue且在HDF valid_range内，升降轨取并集；3D非TIFF NoData，文件没有正式valid_range。",
        "- 3D-only是新增覆盖，3C-only是3D未保留的位置；净增加=3D-only−3C-only。3D的有效输出不等于独立卫星实测，不证明精度提高。",
        "- TIFF没有明确湿度缩放标签；覆盖比较不依赖0.001比例因子，物理量使用仍需产品方说明。","",
        "## 独立海岸线定位核验","",
        f'- 3C使用EASE坐标：{audit["3c_on_ease_valid_center_on_land_pct"]:.3f}%有效中心在陆地；错用等经纬坐标为{audit["3c_on_gll_valid_center_on_land_pct"]:.3f}%。',
        f'- 3D使用GeoTIFF坐标：{audit["3d_on_gll_valid_center_on_land_pct"]:.3f}%；错用EASE坐标为{audit["3d_on_ease_valid_center_on_land_pct"]:.3f}%。',"",
        f'首日积分加密敏感性：{json.dumps(sensitivity,ensure_ascii=False)}。显示位数不代表海岸面积的绝对精度。',"",
        "旧脚本和原图在details/before_fix；逐日结果与坐标诊断在details。"]
    (out/"覆盖比较说明.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--dates",required=True);ap.add_argument("--fig",type=Path)
    ap.add_argument("--band",action="store_true",help="兼容旧接口；以共同陆地口径为准，不再混用纬度带总面积")
    ap.add_argument("--root3c",type=Path,default=ROOT3C);ap.add_argument("--root3d",type=Path,default=ROOT3D)
    ap.add_argument("--output-dir",type=Path,default=DEFAULT_OUT);ap.add_argument("--land-shapefile",type=Path)
    ap.add_argument("--subsamples",type=int,default=4);ap.add_argument("--check-convergence",action="store_true")
    args=ap.parse_args();out=args.output_dir;details=out/"details";details.mkdir(parents=True,exist_ok=True)
    dates=[x.strip() for x in args.dates.split(",") if x.strip()]
    if not dates:
        ap.error("至少提供一个日期")
    if args.band:
        print("--band：旧版纬度带总面积百分比已停用；请查看统一独立陆地口径的coverage_summary.csv。")
    landpath,geometry,landhash=load_land(args.land_shapefile)
    first=load_day(dates[0],args.root3c,args.root3d)
    grid=IntegrationGrid(first["gc"],first["gd"],geometry,landhash,details,args.subsamples)
    audit=alignment_audit(first,geometry);audit.update(land_shapefile=str(landpath),land_sha256=landhash,integration_latitude_range=grid.latitude_range)
    results=[]
    for d in dates:
        day=first if d==dates[0] else load_day(d,args.root3c,args.root3d)
        np.testing.assert_allclose(day["gc"].x_edges,grid.gc.x_edges);np.testing.assert_allclose(day["gc"].y_edges,grid.gc.y_edges)
        if day["gd"]!=grid.gd:raise ValueError(f"{d}: FY3D网格改变，需独立构建积分网格")
        r=grid.measure(day);results.append(r)
        print(f'{d}: 3C {r["fy3c_km2"]/1e6:.3f}, 3D {r["fy3d_km2"]/1e6:.3f} 百万km²; 净增加 {r["net_gain_km2"]/1e6:.3f} (+{r["relative_gain_pct"]:.2f}%), 陆地覆盖 +{r["gain_percentage_points"]:.2f}百分点',flush=True)
    sensitivity={}
    if args.check_convergence:
        fine=IntegrationGrid(first["gc"],first["gd"],geometry,landhash,details,args.subsamples*2).measure(first)
        sensitivity={k:dict(coarse_km2=results[0][k],fine_km2=fine[k],difference_pct=100*(fine[k]-results[0][k])/results[0][k]) for k in ("land_km2","fy3c_km2","fy3d_km2","net_gain_km2")}
    with (out/"coverage_summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    (details/"coverage_results.json").write_text(json.dumps(dict(results=results,alignment=audit,subsamples=args.subsamples,convergence=sensitivity),ensure_ascii=False,indent=2),encoding="utf-8")
    write_report(results,audit,args.subsamples,sensitivity,landpath,out)
    if args.fig:draw(first,results[0],geometry,args.fig)
    print("输出：",out)


if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8")
    main()
