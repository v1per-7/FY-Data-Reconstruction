"""Full-calendar support audit and paired center/patch holdout evaluation.

This reads existing checkpoints. It does not train or select models on test data.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

from run_fy3c_spatiotemporal_pilot import (
    CENTER_3, CENTER_5, PATCH_3, DEFAULT_REFERENCE, DEFAULT_DATA_ROOT,
    CenterModernTCN, discover_files, extract_patches, orbit_composite,
    contiguous_gap_lengths,
)
from run_fy3c_saits_comparison import hidden_masks, write_json
from run_fy3c_saits_pilot import linear_interpolation, metric_record

METHOD_LABELS = {
    "linear": "时间线性插值",
    "neighbor": "同日邻域均值＋时间回退",
    "temporal": "ModernTCN 单像元",
    "spatial": "ModernTCN 3×3通道",
    "saits": "SAITS 历史31天",
}
SCENE_LABELS = {"random_20pct": "随机20%", "gap_1d": "1天", "gap_3d": "3天", "gap_7d": "7天", "gap_14d": "14天"}


def write_rows(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def audit_full_year(data, files, year, folder):
    cached = folder / f"support_full_calendar_{year}.npz"
    if cached.exists():
        with np.load(cached) as loaded:
            return {key: loaded[key] for key in loaded.files}
    dates = data["dates"]
    take = np.asarray([str(value).startswith(str(year)) for value in dates])
    year_dates = dates[take]
    center = data["series"][take]
    coords = data["coords"].astype(np.int64)
    count3 = np.zeros(center.shape, np.uint8)
    count5 = np.zeros(center.shape, np.uint8)
    source_file = np.zeros(len(year_dates), bool)
    neighbor_mean = np.full(center.shape, np.nan, np.float32)
    for day, stamp in enumerate(year_dates):
        from datetime import date
        current = date.fromisoformat(str(stamp))
        if current not in files:
            continue
        with h5py.File(files[current], "r") as hdf:
            grid = orbit_composite(hdf)
        patch = extract_patches(grid, coords[:, 0], coords[:, 1], 2)
        np.testing.assert_allclose(patch[:, CENTER_5], center[day], rtol=0, atol=1e-6, equal_nan=True)
        near = patch[:, PATCH_3].copy()
        near[:, CENTER_3] = np.nan
        patch[:, CENTER_5] = np.nan
        count3[day] = np.isfinite(near).sum(axis=1)
        count5[day] = np.isfinite(patch).sum(axis=1)
        neighbor_mean[day] = np.divide(np.nansum(near, axis=1), count3[day],
                                        out=np.full(len(coords), np.nan, np.float32), where=count3[day] > 0)
        source_file[day] = True
    result = dict(center=center, count3=count3, count5=count5, dates=year_dates,
                  source_file=source_file, neighbor_mean=neighbor_mean)
    np.savez_compressed(cached, **result)
    print(f"Full-calendar audit {year}: {len(year_dates)} days, {source_file.sum()} files, {len(coords)} fixed pixels", flush=True)
    return result


def extended_neighbor_support(counts, radius):
    available = counts > 0
    expanded = available.copy()
    for offset in range(1, radius + 1):
        expanded[offset:] |= available[:-offset]
        expanded[:-offset] |= available[offset:]
    return expanded


def full_audit_summary(audits, groups, folder):
    rows, gap_rows, corr_rows = [], [], []
    for year, audit in audits.items():
        center = audit["center"]
        missing = ~np.isfinite(center)
        present = audit["source_file"][:, None]
        for side, key in ((3, "count3"), (5, "count5")):
            counts = audit[key]
            for scope, targets in (("all_calendar_days", missing), ("existing_files_only", missing & present)):
                for group_id, group_name in ((None, "all"), (0, "low"), (1, "medium"), (2, "high")):
                    mask = targets if group_id is None else targets & (groups == group_id)[None, :]
                    for time_radius in (0, 1, 3, 7):
                        support = extended_neighbor_support(counts, time_radius)
                        n = int(mask.sum())
                        rows.append(dict(year=year, neighborhood=f"{side}x{side}", scope=scope,
                                         observation_group=group_name, time_radius_days=time_radius,
                                         natural_missing_pixel_days=n,
                                         supported_pixel_days=int((support & mask).sum()),
                                         support_fraction=float((support & mask).sum()/n) if n else None,
                                         mean_same_day_neighbors=float(counts[mask].mean()) if n else None,
                                         missing_source_days=int((~audit["source_file"]).sum())))
        # A run reaching either year edge is censored; internal runs are exact
        # calendar gap lengths, including missing-file days.
        lengths_all, lengths_internal = [], []
        for pixel in range(center.shape[1]):
            m = missing[:, pixel]
            edges = np.diff(np.r_[False, m, False].astype(np.int8))
            starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            lengths_all.extend((ends-starts).tolist())
            lengths_internal.extend((ends-starts)[(starts > 0) & (ends < len(center))].tolist())
        for scope, lengths in (("all_including_boundary_censored", lengths_all), ("internal_uncensored", lengths_internal)):
            a = np.asarray(lengths)
            gap_rows.append(dict(year=year, scope=scope, gap_runs=len(a), median_days=float(np.median(a)),
                                 p75_days=float(np.quantile(a, .75)), p90_days=float(np.quantile(a, .90)),
                                 max_days=int(a.max()), fraction_longer_7d=float((a > 7).mean()),
                                 fraction_longer_14d=float((a > 14).mean()),
                                 missing_days_in_gaps_longer7_fraction=float(a[a>7].sum()/a.sum()),
                                 missing_days_in_gaps_longer14_fraction=float(a[a>14].sum()/a.sum())))
        # Differences suppress persistent spatial levels and much of the slow
        # seasonal signal; this is not a fully deseasonalized anomaly metric.
        for mode in ("raw", "consecutive_daily_difference"):
            a, b = center, audit["neighbor_mean"]
            if mode != "raw":
                a, b = np.diff(a, axis=0), np.diff(b, axis=0)
            rs = []
            for pixel in range(a.shape[1]):
                keep = np.isfinite(a[:, pixel]) & np.isfinite(b[:, pixel])
                x, y = a[keep, pixel], b[keep, pixel]
                if len(x) >= 30 and np.std(x) > 1e-8 and np.std(y) > 1e-8:
                    rs.append(float(np.corrcoef(x, y)[0, 1]))
            corr_rows.append(dict(year=year, comparison=mode, minimum_pairs=30, pixels=len(rs),
                                  pearson_median=float(np.median(rs)), p25=float(np.quantile(rs,.25)),
                                  p75=float(np.quantile(rs,.75))))
        np.savez_compressed(folder/f"gap_lengths_{year}.npz", all=np.asarray(lengths_all), internal=np.asarray(lengths_internal))
    write_rows(folder/"natural_neighbor_support_full_year.csv", rows)
    write_rows(folder/"natural_gap_lengths_full_year.csv", gap_rows)
    write_rows(folder/"center_neighbor_correlation.csv", corr_rows)
    return rows, gap_rows, corr_rows


def make_eval_input(patches, hide, mode, scenario):
    result = patches.copy()
    if mode == "center_only":
        result[:, :, CENTER_3][hide] = np.nan
    elif mode == "patch_block":
        # Same central calendar gap, but all spatial channels are unavailable.
        if scenario == "random_20pct":
            result[hide] = np.nan
        else:
            length = int(scenario.split("_")[1][:-1])
            start = (31-length)//2
            result[:, start:start+length, :] = np.nan
    else:
        raise ValueError(mode)
    return result


def predict(model, x, mean, std, device, guard=None):
    center = model.center_channel
    outputs = []
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(x), 64):
            if guard is not None:
                guard()
            chunk = x[offset:offset+64]
            valid = np.isfinite(chunk)
            values = torch.from_numpy(np.nan_to_num((chunk-mean)/std).astype(np.float32)).to(device)
            visible = torch.from_numpy(valid).to(device)
            result = model(values, visible)[:, :, center].cpu().numpy()*std+mean
            result[np.isfinite(chunk[:, :, center])] = chunk[:, :, center][np.isfinite(chunk[:, :, center])]
            outputs.append(result)
    return np.concatenate(outputs)


def summarize_error(pred, truth, mask, **identity):
    return {**identity, **metric_record(identity["scenario"], identity["method"],
                pred[..., None], truth[..., None], mask[..., None])}


def bootstrap_difference(predictions, baseline, truth, pixels, reps=500):
    # Seeds are held fixed; resample whole pixel trajectories to retain repeated
    # windows and dates within a pixel. Spatial blocks remain a future check.
    ids, inverse = np.unique(pixels, return_inverse=True)
    counts = np.bincount(inverse).astype(float)
    base_sq = np.bincount(inverse, weights=(baseline-truth)**2)
    model_sq = np.stack([np.bincount(inverse, weights=(pred-truth)**2, minlength=len(ids)) for pred in predictions])
    rng = np.random.default_rng(20261111)
    differences = []
    for _ in range(reps):
        w = np.bincount(rng.integers(0,len(ids),len(ids)),minlength=len(ids))
        denom = w@counts
        differences.append(float(np.sqrt((model_sq@w)/denom).mean()-np.sqrt((base_sq@w)/denom)))
    observed = float(np.sqrt(np.mean((predictions-truth[None,:])**2, axis=1)).mean()-np.sqrt(np.mean((baseline-truth)**2)))
    return dict(rmse_difference=observed, ci95_lower=float(np.quantile(differences,.025)),
                ci95_upper=float(np.quantile(differences,.975)), bootstrap_reps=reps, unique_pixels=len(ids))


def evaluate_checkpoints(root, data, patch_data, seeds, reference, device):
    from run_fy3c_spatiotemporal_pilot import InMemoryThermalGuard
    guard = InMemoryThermalGuard()
    rows, grouped, comparisons, arrays, target_audit = [], [], [], {}, []
    for year, split in ((2018,"validation"),(2019,"test")):
        patch = patch_data[f"patch_{year}"][:, :, PATCH_3]
        truth = data[f"core_{year}"][...,0]
        masks = {k:v[...,0] for k,v in hidden_masks(data[f"core_{year}"],data[f"random_mask_{year}"]).items()}
        for mode in ("center_only","patch_block"):
            for scenario, hide in masks.items():
                x = make_eval_input(patch,hide,mode,scenario)
                linear = linear_interpolation(x[:,:,CENTER_3:CENTER_3+1])[...,0]
                neighbors = np.delete(x,CENTER_3,axis=2)
                counts = np.isfinite(neighbors).sum(axis=2)
                neighbor = np.divide(np.nansum(neighbors,axis=2),counts,
                                     out=linear.copy(),where=counts>0)
                key = f"{split}_{mode}_{scenario}"
                arrays[key+"_truth"] = truth[hide]
                sample, day = np.where(hide)
                arrays[key+"_pixel"] = data[f"pixels_{year}"][sample]
                arrays[key+"_date"] = data[f"starts_{year}"][sample]+day
                unique_targets=np.unique(np.column_stack((arrays[key+"_pixel"],arrays[key+"_date"])),axis=0)
                target_audit.append(dict(split=split,mode=mode,scenario=scenario,target_occurrences=int(hide.sum()),
                                         unique_pixel_dates=len(unique_targets),
                                         repeated_occurrences=int(hide.sum())-len(unique_targets)))
                arrays[key+"_neighbor_count"] = counts[hide]
                arrays[key+"_linear"] = linear[hide]
                arrays[key+"_neighbor"] = neighbor[hide]
                for method,pred in (("linear",linear),("neighbor",neighbor)):
                    rows.append(summarize_error(pred,truth,hide,split=split,mode=mode,scenario=scenario,method=method,seed=0))
                for label,channels in (("temporal",1),("spatial_3x3",9)):
                    predictions = []
                    for seed in seeds:
                        checkpoint = torch.load(root/f"details/{label}_seed{seed}/best_model.pt",map_location="cpu",weights_only=False)
                        model = CenterModernTCN(channels,31).to(device)
                        model.load_state_dict(checkpoint["state_dict"])
                        model_input = x if channels == 9 else x[:,:,CENTER_3:CENTER_3+1]
                        pred = predict(model,model_input,float(data["mean"]),float(data["std"]),device,guard)
                        method = "spatial" if channels == 9 else "temporal"
                        rows.append(summarize_error(pred,truth,hide,split=split,mode=mode,scenario=scenario,method=method,seed=seed))
                        pred_points = pred[hide]
                        if not np.isfinite(pred_points).all():
                            raise FloatingPointError(f"Nonfinite prediction: {key}, {label}, {seed}")
                        predictions.append(pred_points)
                        for group_name,condition in (("neighbor_none",counts==0),("neighbor_available",counts>0)):
                            group_mask = hide & condition
                            grouped.append(summarize_error(pred,truth,group_mask,split=split,mode=mode,scenario=scenario,method=method,seed=seed,group=group_name))
                        for gid,gname in enumerate(("low","medium","high")):
                            condition = (data["observation_group"][data[f"pixels_{year}"]]==gid)[:,None]
                            grouped.append(summarize_error(pred,truth,hide&condition,split=split,mode=mode,scenario=scenario,method=method,seed=seed,group=gname))
                        del model
                    arrays[key+"_"+method] = np.stack(predictions)
                    if split == "test":
                        comparisons.append(dict(mode=mode,scenario=scenario,method=method,baseline="linear",
                             **bootstrap_difference(np.stack(predictions),linear[hide],truth[hide],arrays[key+"_pixel"])))
                        if method == "spatial":
                            comparisons.append(dict(mode=mode,scenario=scenario,method=method,baseline="neighbor",
                                 **bootstrap_difference(np.stack(predictions),neighbor[hide],truth[hide],arrays[key+"_pixel"])))
                            temporal=arrays[key+"_temporal"]
                            same_seed_diff=np.sqrt(np.mean((np.stack(predictions)-truth[hide][None,:])**2,axis=1))-np.sqrt(np.mean((temporal-truth[hide][None,:])**2,axis=1))
                            comparisons.append(dict(mode=mode,scenario=scenario,method=method,baseline="temporal",
                                 rmse_difference=float(same_seed_diff.mean()),
                                 seeds_spatial_better=int((same_seed_diff<0).sum()),
                                 note="paired seed differences; no CI for this row"))
                # Same truth, target count, and interpolation values as previous
                # baseline. For patch blocking the center input remains the same.
                for seed in seeds:
                    old_path = reference/f"A_31d_random_seed{seed}/test_predictions.npz"
                    if split == "test":
                        with np.load(old_path) as old:
                            np.testing.assert_allclose(old[f"{scenario}_truth"],truth[hide],rtol=0,atol=1e-6)
                            np.testing.assert_allclose(old[f"{scenario}_linear"],linear[hide],rtol=0,atol=1e-6)
                            np.testing.assert_array_equal(old[f"{scenario}_pixel"],arrays[key+"_pixel"])
                            np.testing.assert_array_equal(old[f"{scenario}_date_index"],arrays[key+"_date"])
                            saits = np.full(truth.shape,np.nan,np.float32)
                            saits[hide] = old[f"{scenario}_saits"]
                        rows.append(summarize_error(saits,truth,hide,split=split,mode=mode,scenario=scenario,method="saits",seed=seed))
                print(f"Paired audit/evaluation {key}: {hide.sum()} targets; same-day neighbor support={np.mean(counts[hide]>0):.1%}",flush=True)
    details = root/"details"
    write_rows(details/"evaluation_all.csv",rows)
    write_rows(details/"evaluation_groups.csv",grouped)
    write_rows(details/"paired_pixel_bootstrap.csv",comparisons)
    write_rows(details/"target_count_audit.csv",target_audit)
    np.savez_compressed(details/"paired_predictions.npz",**arrays)
    return rows,grouped,comparisons,arrays


def aggregate_rows(rows):
    result=[]
    for split in ("validation","test"):
        for mode in ("center_only","patch_block"):
            for scenario in SCENE_LABELS:
                for method in METHOD_LABELS:
                    selected=[r for r in rows if (r["split"],r["mode"],r["scenario"],r["method"])==(split,mode,scenario,method)]
                    if not selected:continue
                    item=dict(split=split,mode=mode,scenario=scenario,method=method,n=selected[0]["n"],seeds=len(selected))
                    for key in ("mae","rmse","bias","pearson","prediction_coverage"):
                        v=np.asarray([r[key] for r in selected],float)
                        item[key]=float(v.mean())
                        item[key+"_sd"]=float(v.std(ddof=1)) if len(v)>1 else 0.
                    result.append(item)
    return result


def set_fonts():
    available={font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei","SimHei","Noto Sans CJK SC"):
        if name in available:
            plt.rcParams["font.sans-serif"]=[name,"DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"]=False


def figures(root,summary,audits,support,seeds):
    set_fonts()
    core=root/"core_results";core.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.6),sharey=True)
    for ax,mode,title in zip(axes,("center_only","patch_block"),("仅中心像元遮挡：邻域可提供同期值","整个3×3区域同步遮挡：压力测试")):
        scenes=("random_20pct","gap_7d","gap_14d")
        for index,method in enumerate(METHOD_LABELS):
            chosen=[next(r for r in summary if (r["split"],r["mode"],r["scenario"],r["method"])==("test",mode,s,method)) for s in scenes]
            ax.bar(np.arange(3)+(index-2)*.15,[r["rmse"] for r in chosen],.145,
                   yerr=[r["rmse_sd"] for r in chosen],capsize=2,label=METHOD_LABELS[method])
        ax.set_xticks(np.arange(3),[SCENE_LABELS[s] for s in scenes]);ax.set_title(title,fontsize=11)
        ax.set_xlabel("2019年人工缺失场景");ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("RMSE（cm³/cm³，越低越好）")
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",ncol=3,fontsize=9)
    fig.tight_layout(rect=[0,.13,1,1]);fig.savefig(core/"01_时间与空间方法对比.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12.8,4.5))
    for label,color in (("temporal","#2563eb"),("spatial_3x3","#d97706")):
        for seed in seeds:
            with (root/f"details/{label}_seed{seed}/epoch_metrics.csv").open(encoding="utf-8-sig") as f:history=list(csv.DictReader(f))
            for ax,key in zip(axes,("train_loss","validation_mae")):
                ax.plot([int(r["epoch"]) for r in history],[float(r[key]) for r in history],color=color,alpha=.65,
                        label=("纯时间" if label=="temporal" else "3×3邻域")+f" 种子{str(seed)[-2:]}")
    original=root/"details/convergence_exact_seed20261026/epoch_metrics.csv"
    if original.exists():
        with original.open(encoding="utf-8-sig") as f:history=list(csv.DictReader(f))
        for ax,key in zip(axes,("train_loss","val_mae_cm3_cm3")):
            ax.plot([int(r["epoch"]) for r in history],[float(r[key]) for r in history],
                    color="#111827",ls="--",lw=1.5,label="原协议延长训练 单种子")
    for ax in axes:ax.axvline(20,color="gray",ls=":",lw=1)
    axes[0].set_title("训练损失：被遮挡中心值的归一化MSE");axes[1].set_title("2018验证MAE：随机20%遮挡")
    for ax in axes:ax.set_xlabel("训练轮次");ax.grid(alpha=.25)
    axes[0].set_ylabel("MSE");axes[1].set_ylabel("MAE（cm³/cm³）");axes[1].legend(fontsize=8,ncol=2)
    fig.tight_layout();fig.savefig(core/"02_延长训练与收敛.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12.8,4.5))
    for yi,year in enumerate(audits):
        selected=[r for r in support if r["year"]==year and r["observation_group"]=="all" and r["scope"]=="all_calendar_days"]
        for si,side in enumerate(("3x3","5x5")):
            v=[next(r["support_fraction"] for r in selected if r["neighborhood"]==side and r["time_radius_days"]==rad)*100 for rad in (0,1,3,7)]
            axes[0].plot([0,1,3,7],v,marker="o",label=f"{year} {side}")
        with np.load(root/f"details/gap_lengths_{year}.npz") as gap:
            a=gap["internal"]
        bins=[int((a==1).sum()),int(((a>=2)&(a<=3)).sum()),int(((a>=4)&(a<=7)).sum()),int(((a>=8)&(a<=14)).sum()),int((a>=15).sum())]
        axes[1].bar(np.arange(5)+(yi-.5)*.35,np.asarray(bins)/len(a)*100,.34,label=str(year))
    axes[0].set(title="真实中心缺失：邻域至少有一个观测的比例",xlabel="允许邻域观测前后移动的天数",ylabel="有观测支持的缺失像元日（%）")
    axes[0].set_ylim(0,105);axes[0].legend(fontsize=8);axes[0].grid(alpha=.25)
    axes[1].set(title="自然连续缺口长度分布（剔除跨年截断段）",ylabel="缺口段数量占比（%）")
    axes[1].set_xticks(np.arange(5),["1天","2—3天","4—7天","8—14天","≥15天"]);axes[1].legend();axes[1].grid(axis="y",alpha=.25)
    fig.tight_layout();fig.savefig(core/"03_真实缺口与邻域支持.png",dpi=180);plt.close(fig)


def write_interpretation(root,summary,support,gaps,correlations,comparisons,seeds,predictions):
    def score(mode,scenario,method):
        return next(r for r in summary if (r['split'],r['mode'],r['scenario'],r['method'])==('test',mode,scenario,method))
    def supp(year,side,radius):
        return next(r for r in support if r['year']==year and r['neighborhood']==side and
                    r['scope']=='all_calendar_days' and r['observation_group']=='all' and r['time_radius_days']==radius)
    lines=["# FY-3C邻域支持与最小时空填补实验", "",
           "本轮完成固定像元真实缺口诊断、延长训练检查，以及纯时间与3×3邻域输入的配对对照。先阅读本说明和三张图即可；指标表只保留随机20%、7天和14天三类场景。", "",
           "## 数据与实验设置", "",
           "固定4096个训练期筛选像元，2014—2017年训练8000个窗口，2018年验证2000个，2019年探索性评价2000个；每窗31天，原本至少5个中心有效值。保持历史窗口、目标像元和评价掩膜不变。测试真值、日期、像元及线性插值结果与历史SAITS预测逐项核对。", "",
           "两种ModernTCN各用3个种子，Adam学习率0.001、batch32、最多60轮、验证MAE连续10轮不改善早停。两种模型使用相同中心值动态随机20%遮挡与中心MSE监督；空间模型额外看到按行列固定排序的8个邻居，属于多通道输入，没有显式二维卷积。官方核心保留，项目适配层为全缺失邻居通道使用中性归一化统计。", "",
           "按2018年固定随机20%验证MAE选择每次检查点。2019年在此前实验已被多次查看，因此本轮不构成全新盲测；压力测试未用来重新选择检查点。新对照相较上一轮还改变了batch和训练遮挡随机流，跨轮比较不能把变化全部归因于轮数；另外单独补原协议batch64的单种子收敛检查。", "",
           "## 一 真实缺口与邻域信息", "",
           "统计对象为固定4096像元的2016和2018完整日历，而非全部陆地。分母是这些像元自然缺失的像元日；包括缺源文件日，详细表另给仅源文件存在日期的结果。邻域均排除中心，不把中心自身或零填充值当作邻居观测。", "",
           "| 年份 | 自然缺失像元日 | 同日3×3支持率 | 同日5×5支持率 | 前后3天3×3支持率 | 前后3天5×5支持率 |", "|---|---:|---:|---:|---:|---:|"]
    for year in (2016,2018):
        a=supp(year,'3x3',0)
        lines.append(f"|{year}|{a['natural_missing_pixel_days']:,}|{a['support_fraction']:.1%}|{supp(year,'5x5',0)['support_fraction']:.1%}|{supp(year,'3x3',3)['support_fraction']:.1%}|{supp(year,'5x5',3)['support_fraction']:.1%}|")
    lines += ["", "支持率只表示至少存在一个邻域观测，不能解释为可准确填补的比例；允许前后日期属于离线历史重建，实时使用需另做仅过去日期的验证。低观测组结果在details中单列，当前样本排除了长期极少观测像元，不能直接推广到从未观测的陆地。", ""]
    for year in (2016,2018):
        internal=next(r for r in gaps if r['year']==year and r['scope']=='internal_uncensored')
        whole=next(r for r in gaps if r['year']==year and r['scope']=='all_including_boundary_censored')
        lines += [f"{year}年：未被年界截断的自然缺口中位数为{internal['median_days']:.0f}天，P90为{internal['p90_days']:.0f}天；超过7天的缺口仅占段数{internal['fraction_longer_7d']:.1%}，却占这些完整缺口缺失天数的{internal['missing_days_in_gaps_longer7_fraction']:.1%}。若包括年界截断段，超过7天的缺口占全年缺失像元日约{whole['missing_days_in_gaps_longer7_fraction']:.1%}；跨年缺口真实长度可能更长。", ""]
    corr=next(r for r in correlations if r['year']==2018 and r['comparison']=='consecutive_daily_difference')
    lines += [f"在具备至少30对有效样本的2018年像元中，中心值与同日邻域均值的一日差分相关中位数为{corr['pearson_median']:.3f}。这支持邻域对短期变化具有信息，但仅对中心和邻域同时有效的样本成立；不是自然缺失位置的精度证明，也不是完全去季节异常相关。", "",
              "## 二 时间与空间方法的误差对照", "",
              "RMSE单位为cm³/cm³，越低越好；模型数值是3个种子分别计算后平均，简单方法只有一套确定结果。", "",
              "| 遮挡方式 | 场景 | 时间插值 | 简单邻域＋时间回退 | 单像元ModernTCN | 3×3 ModernTCN |", "|---|---|---:|---:|---:|---:|"]
    for mode in ('center_only','patch_block'):
        for scenario in ('random_20pct','gap_7d','gap_14d'):
            values=[score(mode,scenario,m)['rmse'] for m in ('linear','neighbor','temporal','spatial')]
            lines.append('|'+('仅遮中心' if mode=='center_only' else '整个3×3同步遮挡')+'|'+SCENE_LABELS[scenario]+'|'+'|'.join(f'{v:.5f}' for v in values)+'|')
    rand=score('center_only','random_20pct','spatial')['rmse'];linear=score('center_only','random_20pct','linear')['rmse']
    pressure=score('patch_block','gap_7d','spatial')['rmse'];pbase=score('patch_block','gap_7d','linear')['rmse']
    vals=predictions['test_center_only_random_20pct_neighbor_count']
    lines += ["", f"仅遮中心的随机场景，3×3模型RMSE相对时间插值变化为{(rand/linear-1)*100:+.1f}%；但该场景{np.mean(vals>0):.1%}的评价目标有同日邻居，明显高于真实缺失支持率。这个结果说明可用邻域有价值，不能据此宣称真实缺失已获得相同改善。", "",
              f"整个3×3区域同步缺失的7天压力测试，空间模型相对插值RMSE变化为{(pressure/pbase-1)*100:+.1f}%。该场景保持中心评价真值及可见中心时间序列不变，只移除同期邻居，用于区分同日空间信息带来的收益和缺失模式变化下的退化。", "",
              "空间块压力测试是额外的分布变化诊断：当前训练只遮中心，并未针对成片缺失训练。不能据此断言所有时空方法均无效。简单空间基线在没有同期邻居时回退插值，因而压力场景与插值相同。", "",
              "SAITS历史31天结果列入图表作背景对照，但其损失和训练预算不同；两种ModernTCN的参数量也随通道数改变，因此本轮证明的是空间输入方案的作用，并非完全匹配参数量的结构消融。", "",
              "## 三 收敛检查", ""]
    for label in ('temporal','spatial_3x3'):
        for seed in seeds:
            done=json.loads((root/f'details/{label}_seed{seed}/completed.json').read_text(encoding='utf-8'))
            lines.append(f"- {'单像元' if label=='temporal' else '3×3'}，种子{seed}：运行{done['epochs_completed']}轮，最佳第{done['best_epoch']}轮，验证MAE={done['best_validation_mae']:.5f}。")
    exact=root/'details/convergence_exact_seed20261026/completed.json'
    if exact.exists():
        info=json.loads(exact.read_text(encoding='utf-8'))
        lines += ['',f"保持上一轮batch64和原始随机流的单种子复核：前20轮最佳验证MAE为{info['best_validation_mae_first20']:.5f}，延长后为{info['best_validation_mae']:.5f}，变化{info['relative_mae_change_after20']:+.1f}%，最佳第{info['best_epoch']}轮、实际运行{info['epochs_completed']}轮。其前20轮验证MAE相对原记录最大差异为{info.get('first20_max_abs_validation_mae_difference',float('nan')):.3g}。这一项才可较直接用于讨论延长训练本身的影响。"]
    lines += ["", "早停表明在当前学习率、耐心值和验证场景下停止改善，不保证找到全局最优；到达最大轮次而未满足早停的运行更不能声称充分收敛。", "",
              "## 图表怎么读", "",
              "1. 01_时间与空间方法对比：左侧只遮中心，右侧整个3×3同步遮挡；同一场景评价点相同。柱越低越好，误差棒为种子间标准差，不是独立验证误差或95%置信区间。", 
              "2. 02_延长训练与收敛：左侧训练MSE，右侧2018验证MAE；20轮虚线标出上一轮预算。判断验证曲线是否仍改善，不能仅看训练损失下降。", 
              "3. 03_真实缺口与邻域支持：左侧给真实缺失时的邻域信息可用率，右侧按缺口段数统计长度；较少的长缺口仍可能占据大量缺失天数。", 
              "4. 04_核心指标表：30行＝2种遮挡方式×3种场景×5种方法。相对变化负值为优于插值；n为评分点出现次数，重复情况另见details/target_count_audit.csv。", "",
              "## 下一步路线", "",
              "第一步优先让训练与真实缺失匹配：同时包含中心点缺失、连续时间缺口和整个patch缺失，按真实缺口与邻域支持分层抽样，验证也按这些场景选模，保留插值回退。", "",
              "第二步才增加显式空间模块：在相同样本、遮挡和预算下对比多通道输入与轻量掩膜CNN＋时间骨干，尝试3×3/5×5，并输入有效掩膜、观测距今天数或支持数；用消融识别收益来源。", "",
              "第三步用未参与选模的年份或空间块检验泛化，再做自然缺失的外部产品或站点验证。先完成原生网格区域/短期原型，再考虑全球推理、FY-3D跨卫星延续和0.1°产品。", "",
              "## 证据边界", "",
              "评价标签为原FY观测，不是地面真值。固定像元由训练期观测筛选，当前按年泛化不等于未见区域泛化；未来日期可作为离线填补上下文，不等于实时预测。原生数组邻接不是已经核实的地理距离，正式地理配准仍需确认。", "",
              "details中的像元聚类bootstrap重采样保留同一像元的多日期、窗口关系，条件于固定3个种子，不包含全部训练不确定性或空间块相关。当前验证和测试目标均无重复像元日。推理时保留可见原始观测，输出越界比例在详细指标中保留；本轮没有制作全球无缝产品。", "",
              "没有生成CPU/GPU监测文件。损失、配置、模型、原始预测及核查保存在details中。"]
    (root/'core_results/README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (root/'README.md').write_text('# FY-3C真实缺口与最小时空实验\n\n主要阅读：[核心结果说明](core_results/README.md)。仅需3张图、1张表。\n\n训练及评价细节见details；无硬件监测文件。\n',encoding='utf-8')


def run_report(root,reference=DEFAULT_REFERENCE,data_root=DEFAULT_DATA_ROOT,audit_only=False):
    root=Path(root).resolve();reference=Path(reference);details=root/"details";details.mkdir(exist_ok=True)
    with np.load(reference/"prepared_data.npz") as f:data={k:f[k] for k in f.files}
    files=discover_files(data_root)
    audits={year:audit_full_year(data,files,year,details) for year in (2016,2018)}
    support,gaps,correlations=full_audit_summary(audits,data["observation_group"],details)
    if audit_only:return
    config=json.loads((root/"run_config.json").read_text(encoding="utf-8"))
    seeds=config["seeds"]
    frozen=[]
    for label in ("temporal","spatial_3x3"):
        for seed in seeds:
            entry=json.loads((details/f"{label}_seed{seed}/completed.json").read_text(encoding="utf-8"))
            frozen.append(dict(method=label,seed=seed,best_epoch=entry['best_epoch'],
                               validation_mae=entry['best_validation_mae']))
    decision=dict(checkpoint_rule="2018 fixed random-20% MAE only",checkpoints=frozen,
                  pressure_test_not_used_for_selection=True,test_previously_seen=True)
    path=details/"checkpoint_selection_frozen.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))!=decision:
            raise ValueError("Frozen validation checkpoint selection changed")
    else:write_json(path,decision)
    write_json(root/"run_status.json",dict(stage="evaluating",completed_training_runs=len(seeds)*2))
    torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(.65,0)
    with np.load(details/"neighborhood_windows.npz") as f:patches={k:f[k] for k in f.files}
    rows,groups,comparisons,predictions=evaluate_checkpoints(root,data,patches,seeds,reference,torch.device("cuda:0"))
    summary=aggregate_rows(rows)
    write_rows(details/"evaluation_summary.csv",summary)
    core=root/"core_results";core.mkdir(exist_ok=True)
    table=[]
    for r in summary:
        if r["split"]!="test" or r["scenario"] not in ("random_20pct","gap_7d","gap_14d"):continue
        base=next(v['rmse'] for v in summary if (v['split'],v['mode'],v['scenario'],v['method'])==('test',r['mode'],r['scenario'],'linear'))
        key=f"test_{r['mode']}_{r['scenario']}_neighbor_count"
        table.append(dict(遮挡方式='仅遮中心' if r['mode']=='center_only' else '整个3×3同步遮挡',
                          场景=SCENE_LABELS[r['scenario']],方法=METHOD_LABELS[r['method']],评价点数=r['n'],
                          MAE=r['mae'],RMSE=r['rmse'],RMSE标准差=r['rmse_sd'],
                          相对插值RMSE变化百分比=(r['rmse']/base-1)*100,
                          同期邻域有值目标百分比=float(np.mean(predictions[key]>0))*100))
    write_rows(core/"04_核心指标表.csv",table)
    figures(root,summary,audits,support,seeds)
    write_interpretation(root,summary,support,gaps,correlations,comparisons,seeds,predictions)
    write_json(details/"evaluation_audit.json",dict(identical_test_targets_and_linear_baseline_verified=True,
               modes=["center_only","patch_block"],reference_previously_viewed=True,
               note="Fixed seeds; models selected by 2018 validation. Patch blocking is a stress test; training masks only center values."))
    write_json(root/"run_status.json",dict(stage="completed",training_runs=len(seeds)*2,
               evaluation="center-only and whole-patch masks; full-calendar support audits",
               hardware_monitoring_files_written=False))
    print("Full audit, paired pressure tests and three figures completed",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--reference",type=Path,default=DEFAULT_REFERENCE)
    parser.add_argument("--data-root",type=Path,default=DEFAULT_DATA_ROOT)
    parser.add_argument("--audit-only",action="store_true")
    args=parser.parse_args()
    run_report(args.run,args.reference,args.data_root,args.audit_only)


if __name__=="__main__":main()
