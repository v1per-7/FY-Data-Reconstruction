"""Annual native-grid missingness morphology; no training or geographic assumptions.

Run with the general project Python (SciPy required), not the torch-only env.
The annual observable domain is NOT an independent land/physical-validity mask.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import date, timedelta
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["零散小斑块", "细长/条带候选", "一般块状", "大范围连通缺失"]


def decode(ds):
    raw = ds[:]
    lo, hi = np.asarray(ds.attrs["valid_range"]).ravel()[:2]
    return (raw != np.asarray(ds.attrs["FillValue"]).ravel()[0]) & (raw >= lo) & (raw <= hi)


def component_statistics(missing, broad_threshold):
    """Eight-connected components; classes are heuristic and mutually exclusive.

    Extent uses covariance principal-axis ratio (not bounding box orientation).
    Global seam is not joined; report says components are array-topological.
    """
    labels, n = ndi.label(missing, structure=np.ones((3, 3), dtype=np.uint8))
    if n == 0:
        return labels, np.zeros(1, np.uint8), np.zeros((4, 2), np.int64)
    rr, cc = np.nonzero(missing)
    ids = labels[rr, cc]
    sizes = np.bincount(ids, minlength=n+1)
    denom = np.maximum(sizes, 1)
    sr = np.bincount(ids, weights=rr, minlength=n+1)
    sc = np.bincount(ids, weights=cc, minlength=n+1)
    vr = np.bincount(ids, weights=rr.astype(float)**2, minlength=n+1)/denom - (sr/denom)**2
    vc = np.bincount(ids, weights=cc.astype(float)**2, minlength=n+1)/denom - (sc/denom)**2
    cov = np.bincount(ids, weights=rr*cc, minlength=n+1)/denom - sr*sc/denom**2
    disc = np.sqrt(np.maximum((vr-vc)**2 + 4*cov**2, 0))
    large = np.maximum((vr+vc+disc)/2, 0)
    small = np.maximum((vr+vc-disc)/2, 0)
    ratio = np.sqrt((large+1/12)/(small+1/12))
    kind = np.full(n+1, 3, np.uint8)
    kind[(ratio >= 4) & (sizes >= 5)] = 2
    kind[sizes >= broad_threshold] = 4
    kind[sizes <= 4] = 1
    kind[0] = 0
    counts = np.zeros((4, 2), np.int64)
    for k in range(1, 5):
        chosen = kind == k
        counts[k-1] = chosen.sum(), sizes[chosen].sum()
    return labels, kind, counts


def gap_histograms(valid, domain):
    """Counts complete and boundary-censored runs separately, in chunks."""
    series = valid[:, domain]
    hist = np.zeros((2, len(valid)+1), np.int64)
    for start in range(0, series.shape[1], 20000):
        x = ~series[:, start:start+20000]
        length = np.zeros(x.shape[1], np.int32)
        began_at_boundary = x[0].copy()
        for t in range(len(x)+1):
            now = x[t] if t < len(x) else np.zeros(x.shape[1], bool)
            ended = (length > 0) & ~now
            censored = began_at_boundary | (t == len(x))
            for flag in (0, 1):
                ls = length[ended & (censored == bool(flag))]
                hist[flag] += np.bincount(ls, minlength=hist.shape[1])[:hist.shape[1]]
            began_at_boundary[(length == 0) & now] = t == 0
            length = np.where(now, length+1, 0)
    return hist


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(year, source, output):
    folder = output / str(year)
    details = folder / "details"
    core = folder / "core_results"
    details.mkdir(parents=True, exist_ok=True)
    core.mkdir(exist_ok=True)
    files = {}
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() != ".hdf":
            continue
        match = re.search(r"_(\d{8})_", path.name)
        if match and match[1].startswith(str(year)):
            day = date.fromisoformat(f"{match[1][:4]}-{match[1][4:6]}-{match[1][6:]}")
            if day in files:
                raise ValueError(f"Duplicate source: {day}")
            files[day] = path
    if not files:
        raise FileNotFoundError(f"No data for {year}")
    days = [date(year, 1, 1)+timedelta(days=i) for i in range((date(year+1,1,1)-date(year,1,1)).days)]
    shape = (586, 1383)
    cache = details / "annual_validity_packed.npz"
    fingerprint = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files.values()]
    manifest = details / "sources.json"
    if cache.exists() and manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) == [list(x) for x in fingerprint]:
        z = np.load(cache)
        valid = np.unpackbits(z["packed"], axis=1, count=np.prod(shape)).reshape(len(days), *shape).astype(bool)
        present = z["source_present"]
    else:
        valid = np.zeros((len(days), *shape), bool)
        present = np.zeros(len(days), bool)
        for i, day in enumerate(days):
            if day in files:
                with h5py.File(files[day]) as f:
                    valid[i] = decode(f["VSM_A"]) | decode(f["VSM_D"])
                present[i] = True
            if i % 45 == 0:
                print(f"{year} validity {i+1}/{len(days)}", flush=True)
        np.savez_compressed(cache, packed=np.packbits(valid.reshape(len(days), -1), axis=1), source_present=present,
                            dates=np.asarray([str(x) for x in days]), shape=np.array(shape))
        manifest.write_text(json.dumps(fingerprint, ensure_ascii=False, indent=2), encoding="utf-8")
    domain = valid.any(axis=0)
    np.savez_compressed(details / "observable_domain.npz", domain=domain, valid_days=valid.sum(axis=0))
    broad = max(1000, int(np.ceil(domain.sum()*0.01)))
    totals = np.zeros((4, 2), np.int64)
    daily, examples = [], {}
    count3 = np.zeros(valid.shape, np.uint8)
    previous = None
    for i, day in enumerate(days):
        count3[i] = ndi.convolve(valid[i].astype(np.uint8), np.ones((3,3), np.uint8), mode="constant") - valid[i]
        if not present[i]:
            previous = None
            daily.append(dict(date=str(day), source_present=0, missing_pixels=int(domain.sum()), missing_fraction=1., overlap_previous=np.nan,
                              point=0, stripe=0, block=0, broad=0))
            continue
        missing = domain & ~valid[i]
        labels, kind, counts = component_statistics(missing, broad)
        totals += counts
        overlap = float((missing & previous).sum()/max(1,(missing | previous).sum())) if previous is not None else np.nan
        daily.append(dict(date=str(day), source_present=1, missing_pixels=int(missing.sum()), missing_fraction=float(missing.sum()/domain.sum()),
                          overlap_previous=overlap, **{k:int(v) for k,v in zip(("point","stripe","block","broad"),counts[:,1])}))
        previous = missing
        if day.day == 15 and day.month in (1,4,7,10):
            examples[str(day)] = kind[labels]
            examples[str(day)][valid[i]] = 5
        if i % 45 == 0:
            print(f"{year} morphology {i+1}/{len(days)}", flush=True)
    missing = ~valid[:,domain]
    existing_missing = missing & present[:,None]
    base = int(existing_missing.sum())
    support_rows = []
    for radius in (0,1,3,7):
        near = ndi.maximum_filter1d(count3[:,domain] > 0, size=2*radius+1, axis=0, mode="constant", cval=0)
        support_rows.append(dict(radius_days=radius, missing_pixel_days=base,
                                 supported_pixel_days=int((near & existing_missing).sum()),
                                 support_fraction=float((near & existing_missing).sum()/max(1,base))))
    histogram = gap_histograms(valid, domain)
    summary = [dict(kind=LABELS[i], component_count=int(totals[i,0]), missing_pixel_days=int(totals[i,1]),
                    component_share=float(totals[i,0]/max(1,totals[:,0].sum())),
                    missing_day_share=float(totals[i,1]/max(1,totals[:,1].sum()))) for i in range(4)]
    assert totals[:,1].sum() == base
    assert int((histogram*np.arange(histogram.shape[1])).sum()) == int(missing.sum())
    write_csv(core/"03_缺失形态汇总.csv",summary)
    write_csv(details/"daily_morphology.csv",daily)
    write_csv(details/"neighbor_support.csv",support_rows)
    write_csv(details/"gap_lengths.csv",[dict(days=d,complete_runs=int(histogram[0,d]),boundary_censored_runs=int(histogram[1,d])) for d in range(1,len(days)+1)])
    np.savez_compressed(details/"example_categories.npz", **examples)
    # Bounded training-design allocation: not a literal copy of global shape shares.
    shares = totals[:,1]/max(1,base)
    weights = np.maximum(np.array([shares[0],0.25,shares[2]+shares[3],shares[1]]),0.15)
    weights /= weights.sum()
    weights = weights*0.8 + 0.2/4
    overlap_values=[r["overlap_previous"] for r in daily if np.isfinite(r["overlap_previous"])]
    all_lengths=np.arange(histogram.shape[1])
    complete_days=histogram[0]*all_lengths
    config = dict(year=year, grid_shape=shape, domain_pixels=int(domain.sum()), grid_pixels=int(domain.size),
                  never_observed_pixels=int((~domain).sum()), source_days=int(present.sum()), calendar_days=len(days),
                  missing_source_dates=[str(days[i]) for i in np.flatnonzero(~present)], broad_threshold_pixels=broad,
                  connectivity=8, small_max_pixels=4, stripe_principal_axis_ratio=4,
                  class_missing_day_shares=shares.tolist(),
                  consecutive_missing_jaccard_median=float(np.median(overlap_values)),
                  complete_gap_over7_run_fraction=float(histogram[0,8:].sum()/max(1,histogram[0].sum())),
                  complete_gap_over7_missing_day_fraction=float(complete_days[8:].sum()/max(1,complete_days.sum())),
                  training_modes=["center_random","center_block","patch_block","stripe_block"], training_probabilities=weights.tolist(),
                  domain_note="Annual FY-observable native-grid domain, NOT independent land mask; no latitude/area claims.",
                  morphology_note="Heuristic connected components; broad precedes stripe; no array seam wrapping; boundaries can fragment shapes.")
    (details/"summary.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap=ListedColormap(["#eeeeee","#1b9e77","#d95f02","#7570b3","#e7298a","#c6dbef"])
    fig, axes=plt.subplots(2,2,figsize=(13,9))
    for ax,(stamp,field) in zip(axes.flat,examples.items()):
        ax.imshow(field,cmap=cmap,norm=BoundaryNorm(np.arange(-.5,6.5),6),origin="upper",interpolation="nearest")
        ax.set_title(stamp); ax.set_xlabel("原生网格列"); ax.set_ylabel("原生网格行")
    import matplotlib.patches as mpatches
    handles=[mpatches.Patch(color=cmap(i+1),label=label) for i,label in enumerate(LABELS)]
    handles.extend([mpatches.Patch(color=cmap(5),label="当日有效观测"),mpatches.Patch(color=cmap(0),label="年度范围外")])
    fig.legend(handles=handles,loc="lower center",ncol=3)
    fig.suptitle(f"{year} FY可观测范围内的缺失形态（经验分类，非独立陆地范围）")
    fig.tight_layout(rect=(0,.09,1,.95),h_pad=3); fig.savefig(core/"01_典型缺失形态.png",dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    x=np.arange(4)
    axes[0].bar(x-.18,totals[:,0]/totals[:,0].sum()*100,.36,label="斑块数量占比")
    axes[0].bar(x+.18,shares*100,.36,label="缺失像元日占比")
    axes[0].set_xticks(x,["小斑块","条带候选","一般块状","大范围"]); axes[0].set_ylabel("占比（%）"); axes[0].legend(fontsize=8)
    bins=[(1,1),(2,3),(4,7),(8,14),(15,len(days))]
    h=histogram[0]; ls=np.arange(len(h))
    rc=np.array([h[a:b+1].sum() for a,b in bins]); dc=np.array([(h*ls)[a:b+1].sum() for a,b in bins])
    axes[1].bar(np.arange(5)-.18,rc/rc.sum()*100,.36,label="缺口段数占比")
    axes[1].bar(np.arange(5)+.18,dc/dc.sum()*100,.36,label="缺失天数占比")
    axes[1].set_xticks(range(5),["1天","2–3","4–7","8–14","≥15"]); axes[1].set_title("时间缺口（剔除年界截断段）"); axes[1].legend(fontsize=8)
    axes[2].plot([r["radius_days"] for r in support_rows],[r["support_fraction"]*100 for r in support_rows],"o-")
    axes[2].set_xlabel("允许邻域观测前后移动天数");axes[2].set_ylabel("缺失时3×3邻域支持率（%）");axes[2].set_ylim(0,100)
    fig.suptitle(f"{year} 缺失贡献、时间持续性与邻域信息支持")
    fig.tight_layout();fig.savefig(core/"02_缺失贡献与持续性.png",dpi=160);plt.close(fig)
    text=f"""# {year} 缺失形态快速统计

统计原始升降轨有效观测并集，按HDF填充值和有效范围判断。共{len(days)}个日历日，{present.sum()}天有源文件；缺文件日期：{config['missing_source_dates']}。

## 分母与边界

原生网格共{domain.size:,}像元，其中全年至少一次有效的{domain.sum():,}像元作为本年FY可观测范围；全年从未有效的{(~domain).sum():,}像元单列排除。这个范围不是独立陆地掩膜，不代表所有可反演陆地，跨年比较时需固定参考范围；暂不作真实面积和正式经纬度解释。

空间形态只统计有源文件日的{base:,}个缺失像元日，缺文件日不当成大面积空间块。8邻接：≤4像元为小斑块；≥{broad}像元为大范围；剩余斑块主轴比≥4为条带候选，其余为一般块状。分类为可调整的几何描述，不等于物理缺失成因。大范围优先于条带分类，边界与年度范围会裁切斑块，数组左右边界未连通。

## 结果

""" + "\n".join(f"- {r['kind']}：斑块数量占比{r['component_share']:.1%}，缺失像元日占比{r['missing_day_share']:.1%}。" for r in summary)+f"""

同日3×3邻域支持率{support_rows[0]['support_fraction']:.1%}，允许前后3天为{support_rows[2]['support_fraction']:.1%}。支持表示至少一个观测存在，不是准确填补率。

相邻且都有源文件的日期，缺失范围Jaccard重叠系数中位数为{config['consecutive_missing_jaccard_median']:.3f}（交集/并集），仅描述缺失范围的持续相似性，不是湿度相关系数。完整时间缺口中，超过7天的段数占比{config['complete_gap_over7_run_fraction']:.1%}，却贡献{config['complete_gap_over7_missing_day_fraction']:.1%}的完整缺口缺失天数。

时间缺口包含缺文件日，年界截断段单列；图中的完整段分布不能直接替代全年缺失天数分布。典型图灰色为年度范围外，浅蓝为当日有效观测，其他颜色标记缺失形态，坐标为数组行列，非地理投影图。形态统计未独立剔除冻土或冰雪等反演限制，不能将所有缺失都认定为应直接重建的有效土壤湿度。

训练采用中心随机、中心连续、整片连续、条带连续四类遮挡，概率为{np.round(weights,3).tolist()}。此为参考缺失贡献并设置最低任务份额的设计，不是声称小patch模拟了全球连通斑块的完整分布。连续长度另从本年缺口缺失天数贡献分层抽样，适当保留长缺口。

入口：`scripts/quality/analyze_fy3c_missing_morphology.py --years {year}`。`--years 2016 2017`可扩展，多年输出分别保存，不自动混用年度分母。
"""
    (core/"README.md").write_text(text,encoding="utf-8")
    print(json.dumps(config,ensure_ascii=False),flush=True)
    return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years",nargs="+",type=int,default=[2016])
    parser.add_argument("--source",type=Path,default=Path(r"D:\风云数据\FY-3C_VSM"))
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/diagnostics/fy3c_missing_morphology")
    args=parser.parse_args()
    for year in args.years:
        analyze(year,args.source,args.output)


if __name__=="__main__":
    main()
