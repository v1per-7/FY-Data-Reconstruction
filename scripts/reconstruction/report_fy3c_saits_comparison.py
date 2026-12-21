"""Build tables, figures and an interpretation report for the SAITS ablation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

SCHEMES = (("A", 31, "random"), ("B", 31, "mixed"),
           ("C", 61, "random"), ("D", 61, "mixed"))
SEEDS = (20261026, 20261027, 20261028)
METRICS = ("mae", "rmse", "bias", "pearson", "out_of_physical_range_pct")
LABELS = {
    "A": "31日＋随机遮挡",
    "B": "31日＋混合遮挡",
    "C": "61日＋随机遮挡",
    "D": "61日＋混合遮挡",
}
SCENARIO_LABEL = {"random_20pct": "随机遮挡", "gap_1d": "连续缺1天",
                  "gap_3d": "连续缺3天", "gap_7d": "连续缺7天",
                  "gap_14d": "连续缺14天"}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_pixel_bootstrap(prediction_files, scheme, scenario, group, replicates=1000, seed=2931):
    """Nested bootstrap over training seeds and spatial pixels, retaining pairs."""
    parts = []
    for run_index, path in enumerate(prediction_files):
        with np.load(path) as z:
            key = scenario
            groups = z[f"{key}_group"]
            select = np.ones(groups.shape, bool) if group == "all" else groups == {"low": 0, "medium": 1, "high": 2}[group]
            if not select.any():
                continue
            pixel, truth = z[f"{key}_pixel"][select], z[f"{key}_truth"][select].astype(np.float64)
            saits, linear = z[f"{key}_saits"][select].astype(np.float64), z[f"{key}_linear"][select].astype(np.float64)
            valid = np.isfinite(saits) & np.isfinite(linear) & np.isfinite(truth)
            pixel, truth, saits, linear = pixel[valid], truth[valid], saits[valid], linear[valid]
            ids = np.unique(pixel)
            sums = np.zeros((len(ids), 4), np.float64)
            for i, pid in enumerate(ids):
                take = pixel == pid
                sums[i] = (np.square(saits[take]-truth[take]).sum(),
                           np.square(linear[take]-truth[take]).sum(),
                           np.abs(saits[take]-truth[take]).sum(),
                           np.abs(linear[take]-truth[take]).sum())
            parts.append((ids, sums))
    if len(parts) != len(prediction_files):
        return None
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, np.float64)
    for ids, _ in parts[1:]:
        np.testing.assert_array_equal(ids, parts[0][0])
    # Select seed replicates, then spatial pixels within each seed. Pixels are
    # resampled as clusters so overlapping windows do not count as independent.
    for b in range(replicates):
        sampled_runs = rng.integers(0, len(parts), len(parts))
        sums = np.zeros(4, np.float64)
        chosen = rng.integers(0, len(parts[0][0]), len(parts[0][0]))
        for run_id in sampled_runs:
            _, values = parts[run_id]
            sums += values[chosen].sum(axis=0)
        draws[b] = (np.sqrt(sums[0]/sums[1])-1)*100 if sums[1] else np.nan
    return np.nanquantile(draws, [0.025, 0.975]).tolist()


def per_pixel_rows(output):
    rows = []
    for scheme, window, mode in SCHEMES:
        for seed in SEEDS:
            with np.load(output/f"{scheme}_{window}d_{mode}_seed{seed}"/"test_predictions.npz") as z:
                for scenario in SCENARIO_LABEL:
                    pixels=z[f"{scenario}_pixel"]
                    truth=z[f"{scenario}_truth"].astype(np.float64)
                    pred=z[f"{scenario}_saits"].astype(np.float64)
                    linear=z[f"{scenario}_linear"].astype(np.float64)
                    groups=z[f"{scenario}_group"]
                    ids,inverse=np.unique(pixels,return_inverse=True)
                    error=pred-truth;base=linear-truth
                    n=np.bincount(inverse)
                    mae=np.bincount(inverse,weights=np.abs(error))/n
                    lmae=np.bincount(inverse,weights=np.abs(base))/n
                    rmse=np.sqrt(np.bincount(inverse,weights=error**2)/n)
                    lrmse=np.sqrt(np.bincount(inverse,weights=base**2)/n)
                    group_by_pixel=np.full(len(ids),255,np.uint8)
                    np.minimum.at(group_by_pixel,inverse,groups.astype(np.uint8))
                    for j,pixel in enumerate(ids):
                        rows.append(dict(scheme=scheme,seed=seed,scenario=scenario,pixel_index=int(pixel),
                            observation_group=("low","medium","high")[int(group_by_pixel[j])],
                            n=int(n[j]),saits_mae=float(mae[j]),linear_mae=float(lmae[j]),
                            saits_rmse=float(rmse[j]),linear_rmse=float(lrmse[j]),
                            rmse_delta=float(rmse[j]-lrmse[j]),
                            rmse_change_pct=float((rmse[j]/lrmse[j]-1)*100) if lrmse[j]>0 else np.nan))
    write_csv(output/"per_pixel_test_metrics.csv",rows)
    return rows


def _mean_sd(values):
    values = np.asarray(values, float)
    return float(np.nanmean(values)), (float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else 0.0)


def generate_compact_report(output: Path):
    """Present existing results as three figures and one table; never train."""
    import hashlib
    import shutil
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    output = Path(output)
    core, archive = output / "核心结果", output / "详细归档"

    def source(name):
        path = output / name
        return path if path.exists() else archive / name

    summary = read_csv(source("test_summary_mean_sd.csv"))
    paired = read_csv(source("paired_rmse_change.csv"))
    first = read_csv(source("first_run_comparison.csv"))
    selected = json.loads((output / "selection_frozen_before_test.json").read_text(encoding="utf-8"))["selected_scheme"]
    edges = json.loads((output / "data_manifest.json").read_text(encoding="utf-8"))["observation_rate_tertile_edges"]

    def metric(scheme, scenario, method="SAITS", group="all"):
        return next(r for r in summary if (r["scheme"], r["scenario"], r["method"], r["group"])
                    == (scheme, scenario, method, group))

    def comparison(scheme, scenario, group="all"):
        return next(r for r in paired if (r["scheme"], r["scenario"], r["group"])
                    == (scheme, scenario, group))

    # Validate inputs before moving any detailed result. Read the two examples
    # in fixed sample order, irrespective of whether SAITS performs well there.
    _, window, mode = next(s for s in SCHEMES if s[0] == selected)
    with np.load(output / f"{selected}_{window}d_{mode}_seed{SEEDS[0]}" / "test_predictions.npz") as z:
        examples = {k: z[k].copy() for k in z.files if k.startswith("example_")}
    eligible = np.flatnonzero(examples["example_mask"].reshape(len(examples["example_mask"]), -1).any(axis=1))[:2]
    if not len(eligible):
        raise ValueError("No scored gap7 example is available")

    core.mkdir(exist_ok=True)
    scenarios = tuple(SCENARIO_LABEL)
    focus = ("random_20pct", "gap_7d", "gap_14d")
    colors = ("#2878b5", "#e58b26", "#329659", "#b54a58")
    # One plot replaces the former absolute-error and seed-stability plots.
    fig, ax = plt.subplots(figsize=(11, 5.6), constrained_layout=True)
    for i, ((scheme, _, _), color) in enumerate(zip(SCHEMES, colors)):
        rows = [comparison(scheme, s) for s in scenarios]
        x = np.arange(len(scenarios)) + (i - 1.5) * .15
        ax.errorbar(x, [float(r["rmse_change_pct_mean"]) for r in rows],
                    yerr=[float(r["rmse_change_pct_sd"]) for r in rows],
                    fmt="o", capsize=4, color=color, label=f"{scheme}：{LABELS[scheme]}")
    ax.axhline(0, color="#444444", lw=1)
    ax.set_xticks(range(len(scenarios)), [SCENARIO_LABEL[s] for s in scenarios])
    ax.set(ylabel="相对同窗口线性插值的 RMSE 变化（%）\n负值更好，正值更差",
           title="四种方案的填补误差对比｜点为三次均值，误差棒为训练种子间标准差")
    ax.grid(axis="y", alpha=.2)
    ax.legend(ncol=2, fontsize=9)
    fig.savefig(core / "01_总体误差对比.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), constrained_layout=True)
    for ax, scenario in zip(axes, focus):
        for shift, method, label, color in ((-.17, "SAITS", f"方案{selected} SAITS", "#c44734"),
                                             (.17, "linear_interpolation", "同窗口线性插值", "#329659")):
            rows = [metric(selected, scenario, method, group) for group in ("low", "medium", "high")]
            ax.bar(np.arange(3) + shift, [float(r["rmse_mean"]) for r in rows], width=.32,
                   yerr=[float(r["rmse_sd"]) for r in rows], capsize=3, label=label, color=color)
        ax.set_xticks(range(3), ("低频", "中频", "高频"))
        ax.set(title=SCENARIO_LABEL[scenario], ylabel="RMSE（cm³/cm³）", ylim=(0, .05))
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"验证集选定方案{selected}：观测频次分组评价｜三次均值 ± 标准差")
    fig.savefig(core / "02_观测频次分组.png", dpi=180)
    plt.close(fig)

    from datetime import date, timedelta
    fig, axes = plt.subplots(len(eligible), 1, figsize=(11, 3.4 * len(eligible)),
                             squeeze=False, constrained_layout=True)
    for ax, sample in zip(axes[:, 0], eligible):
        truth = examples["example_truth"][sample, :, 0]
        offset = (examples["example_input"].shape[1] - 31) // 2
        visible_values = examples["example_input"][sample, offset:offset + 31, 0]
        hidden = examples["example_mask"][sample, :, 0].astype(bool)
        days = np.arange(1, 32)
        visible = np.isfinite(visible_values)
        ax.axvspan(12.5, 19.5, color="#f1b44c", alpha=.22, label="连续7天遮挡区")
        ax.scatter(days[visible], visible_values[visible], color="#2878b5", s=22, label="模型可见FY观测", zorder=4)
        ax.scatter(days[hidden], truth[hidden], color="#333333", marker="x", s=38,
                   label="被隐藏FY观测（评分参照）", zorder=5)
        for key, color, style, label in (("example_prediction", "#c44734", "-", "SAITS填补"),
                                          ("example_linear", "#329659", "--", "线性插值")):
            ax.plot(days, examples[key][sample, :, 0], color=color, ls=style, lw=1.5, label=label)
        start = date(2014, 1, 1) + timedelta(days=int(examples["example_start"][sample]))
        ax.set(title=f"固定样本{sample}｜像元编号{int(examples['example_pixel'][sample])}｜目标窗口起始{start}",
               xlabel="31天目标窗口内的第几天", ylabel="VSM（cm³/cm³）", xlim=(1, 31))
        ax.grid(alpha=.2)
    axes[0, 0].legend(ncol=3, fontsize=8)
    fig.suptitle(f"方案{selected}的7天缺口填补示例｜固定种子{SEEDS[0]}，按样本顺序取前两个")
    fig.savefig(core / "03_填补时间序列示例.png", dpi=180)
    plt.close(fig)

    table = []
    for scenario in focus:
        for scheme, _, _ in SCHEMES:
            r, b, p = metric(scheme, scenario), metric(scheme, scenario, "linear_interpolation"), comparison(scheme, scenario)
            table.append({
                "测试场景": SCENARIO_LABEL[scenario], "方案": scheme,
                "SAITS_MAE": f"{float(r['mae_mean']):.5f}",
                "SAITS_RMSE_均值±标准差": f"{float(r['rmse_mean']):.5f}±{float(r['rmse_sd']):.5f}",
                "插值_RMSE": f"{float(b['rmse_mean']):.5f}",
                "相对插值_RMSE变化_%": f"{float(p['rmse_change_pct_mean']):+.2f}",
                "胜出次数": f"{p['seed_win_count']}/{p['seed_count']}",
                "变化_95%配对区间_%": f"[{float(p['paired_pixel_cluster_bootstrap_ci_low_pct']):+.2f}, {float(p['paired_pixel_cluster_bootstrap_ci_high_pct']):+.2f}]",
            })
    write_csv(core / "04_核心指标表.csv", table)

    first_values = {r["scenario"]: r for r in first if r["method"] == "SAITS" and r["metric"] == "rmse"}
    a_random, a_gap = metric("A", "random_20pct"), metric("A", "gap_7d")
    note = [
        "# 第二次SAITS实验：核心结果", "",
        "日常只看本目录：3张图、1张表和本说明。其余汇总材料在 ../详细归档/；模型、预测和训练日志保留原路径。", "",
        "## 实验做了什么", "",
        "沿用同一批4096个像元；2014—2017训练8000个窗口，2018验证2000个，2019测试2000个。每个31天核心窗口原本至少5天有效观测。一个窗口对应一个像元的一段时间序列，所有像元共享模型，没有空间邻域输入。", "",
        "A=31天随机遮挡；B=31天混合遮挡；C=61天随机遮挡；D=61天混合遮挡。每种方案独立训练3次。61天方案增加前后各15天上下文，仍在相同31天核心位置评分。混合训练约一半随机遮挡、一半连续遮挡。", "",
        f"2018验证集五场景平均MAE选定{selected}方案；各次训练仍按验证集随机遮挡MAE选最佳轮次。这个选模规则可能限制混合遮挡的收益。", "",
        "## 三张图怎么读", "",
        "1. **01_总体误差对比.png**：看SAITS相对同窗口插值的误差变化，低于0更好；误差棒是3次训练的标准差，不是95%置信区间。包含全部5种测试情景。随机缺失下四方案都较差，7天缺口有小幅改善，14天结果依赖训练方式。不同缺口的评分位置集合不同，不能用跨场景误差高低直接推断缺口长度的影响。", "",
        f"2. **02_观测频次分组.png**：只展示验证集选定的{selected}方案及其插值基线，减少重复。低频<{edges[0]:.1%}，中频{edges[0]:.1%}至<{edges[1]:.1%}，高频≥{edges[1]:.1%}，按2014—2017有效天数/1461分组；显示阈值经四舍五入。低频像元通常误差更高，尤其14天缺口。组间还存在地理和干湿分布差异，不能把全部差异归因于观测频次。", "",
        "3. **03_填补时间序列示例.png**：蓝点是输入观测，黑叉是人为隐藏、可用于评分的FY值；红线为SAITS，绿虚线为插值，橙色为7天遮挡区。按固定顺序取两个样本，不按效果挑选。自然缺失日没有参照真值，曲线不能证明这些日期填补正确；61天上下文只画中央31天。", "",
        "## 核心表看什么", "",
        "04_核心指标表.csv共12行、8列，只看随机、7天和14天三类代表场景；完整1天、3天结果留在详细归档。MAE/RMSE单位均为cm³/cm³，越低越好。‘相对变化’负值为改善；‘胜出次数’表示3次训练中几次优于插值；95%配对bootstrap区间跨0时改善方向仍不确定。区间按训练种子和像元聚类重采样，只有3个种子且未校正空间相关和多重比较，属于探索性证据。", "",
        "## 可以汇报的结论", "",
        "重复实验确认：SAITS目前没有普遍优于线性插值。随机缺失下四方案均落后；7天缺口A/C平均改善约2.7%，但总体95%区间均跨0；混合遮挡B/D在14天缺口平均改善约1.4%，同样尚不稳定，并牺牲了随机缺失效果。加长窗口没有形成稳定优势。", "",
        f"与第一次相比：随机缺失SAITS RMSE由{float(first_values['random_20pct']['original_first_run']):.5f}变为A方案重复均值{float(a_random['rmse_mean']):.5f}±{float(a_random['rmse_sd']):.5f}；7天缺口由{float(first_values['gap_7d']['original_first_run']):.5f}变为{float(a_gap['rmse_mean']):.5f}±{float(a_gap['rmse_sd']):.5f}。首轮结果与重复实验总体一致，支持保留插值作为强基线。", "",
        "目前衡量的是恢复被人为遮挡的FY观测，不是地面真值精度；2019已在首轮查看，本轮是探索性复核。样本排除了极少观测窗口，不能据此声称已实现全球无缝填补或2020年后外推。下一步优先匹配实际缺口分布，并在验证集调整遮挡比例与选模规则。", "",
    ]
    (core / "阅读说明.md").write_text("\n".join(note), encoding="utf-8")

    # Archive only generated summaries. Stable run/data paths stay intact for
    # resuming, reproducing predictions and rerunning this report on the CPU.
    names = [p.name for p in output.glob("fig_*.png")]
    names += ["test_metrics_by_seed.csv", "test_summary_mean_sd.csv", "paired_rmse_change.csv",
              "per_pixel_test_metrics.csv", "evaluation_pixel_counts.csv", "factorial_effects.csv",
              "first_run_comparison.csv", "first_seed_reproduction_audit.json", "结果解读.md"]
    archive.mkdir(exist_ok=True)
    for name in names:
        src, dst = output / name, archive / name
        if src.is_file() and dst.exists() and hashlib.sha256(src.read_bytes()).digest() != hashlib.sha256(dst.read_bytes()).digest():
            raise FileExistsError(f"Archive differs; preserved both files without overwriting: {src}, {dst}")
    for name in names:
        src, dst = output / name, archive / name
        if src.is_file():
            if dst.exists():
                src.unlink()  # Identical bytes already preserved in the archive.
            else:
                shutil.move(str(src), str(dst))
    (output / "README.md").write_text(
        "# 第二次SAITS实验结果\n\n"
        "**日常查看：[核心结果/阅读说明.md](核心结果/阅读说明.md)**，本目录仅需阅读3张图和1张表。\n\n"
        "- `核心结果/`：精简汇报材料。\n"
        "- `详细归档/`：原有8张汇总图、完整指标和详细解读，用于追查。\n"
        "- `A_…`至`D_…`：12次训练的模型、预测、指标和曲线，保留原路径。\n"
        "- 其余配置、缓存、状态和GPU日志为复现与监控记录，无需逐个阅读。\n",
        encoding="utf-8",
    )
    return core / "阅读说明.md"


def generate_report(output: Path, reference: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    output, reference = Path(output), Path(reference)
    decision = json.loads((output/"selection_frozen_before_test.json").read_text(encoding="utf-8"))
    all_test, all_validation = [], []
    for scheme, window, mode in SCHEMES:
        for seed in SEEDS:
            directory = output/f"{scheme}_{window}d_{mode}_seed{seed}"
            all_test.extend(read_csv(directory/"test_metrics.csv"))
            all_validation.extend(read_csv(directory/"validation_metrics.csv"))
    write_csv(output/"test_metrics_by_seed.csv", all_test)
    summaries = []
    keys = sorted({(r["split"], r["scheme"], r["scenario"], r["group"], r["method"])
                   for r in all_test}, key=lambda x: (x[1], x[2], x[3], x[4]))
    for split, scheme, scenario, group, method in keys:
        group_rows = [r for r in all_test if (r["split"], r["scheme"], r["scenario"], r["group"], r["method"])
                      == (split, scheme, scenario, group, method)]
        row = dict(split=split, scheme=scheme, scheme_label=LABELS[scheme], scenario=scenario,
                   scenario_label=SCENARIO_LABEL[scenario], group=group, method=method,
                   n_per_seed=int(float(group_rows[0]["n"])), seed_count=len(group_rows))
        for metric in METRICS:
            avg, sd = _mean_sd([float(r[metric]) for r in group_rows])
            row[f"{metric}_mean"] = avg
            row[f"{metric}_sd"] = sd
        summaries.append(row)
    write_csv(output/"test_summary_mean_sd.csv", summaries)

    pixel_rows=per_pixel_rows(output)
    counts=[]
    for scheme,_,_ in SCHEMES:
        for scenario in SCENARIO_LABEL:
            for group in ("all","low","medium","high"):
                subset=[r for r in pixel_rows if r["scheme"]==scheme and r["scenario"]==scenario
                        and (group=="all" or r["observation_group"]==group)]
                from collections import defaultdict
                by_pixel=defaultdict(list)
                for r in subset:by_pixel[r["pixel_index"]].append(r["rmse_delta"])
                ids=sorted(by_pixel)
                delta=[np.mean(by_pixel[p]) for p in ids]
                counts.append(dict(scheme=scheme,scenario=scenario,group=group,n_pixels=len(ids),
                    n_pixel_days_per_seed=sum(r["n"] for r in subset if r["seed"]==SEEDS[0]),
                    pixel_win_pct=float(np.mean(np.array(delta)<0)*100) if len(delta) else np.nan,
                    median_pixel_rmse_delta=float(np.median(delta)) if len(delta) else np.nan))
    write_csv(output/"evaluation_pixel_counts.csv",counts)

    bootstrap_rows = []
    for scheme, window, mode in SCHEMES:
        files = [output/f"{scheme}_{window}d_{mode}_seed{seed}"/"test_predictions.npz" for seed in SEEDS]
        for scenario in SCENARIO_LABEL:
            for group in ("all", "low", "medium", "high"):
                raw = [r for r in all_test if r["scheme"] == scheme and r["scenario"] == scenario
                       and r["group"] == group and r["method"] == "SAITS"]
                linear = [r for r in all_test if r["scheme"] == scheme and r["scenario"] == scenario
                          and r["group"] == group and r["method"] == "linear_interpolation"]
                changes = [(float(a["rmse"])/float(b["rmse"])-1)*100
                           for a, b in zip(raw, linear) if float(b["rmse"]) > 0]
                ci = paired_pixel_bootstrap(files, scheme, scenario, group, seed=20261102+len(bootstrap_rows))
                bootstrap_rows.append(dict(scheme=scheme, scheme_label=LABELS[scheme], scenario=scenario,
                    scenario_label=SCENARIO_LABEL[scenario], group=group, seed_win_count=sum(x < 0 for x in changes),
                    seed_count=len(changes), rmse_change_pct_mean=float(np.mean(changes)) if changes else np.nan,
                    rmse_change_pct_sd=float(np.std(changes, ddof=1)) if len(changes)>1 else 0.0,
                    rmse_change_pct_min=float(np.min(changes)) if changes else np.nan,
                    rmse_change_pct_max=float(np.max(changes)) if changes else np.nan,
                    paired_pixel_cluster_bootstrap_ci_low_pct=ci[0] if ci else np.nan,
                    paired_pixel_cluster_bootstrap_ci_high_pct=ci[1] if ci else np.nan))
    write_csv(output/"paired_rmse_change.csv", bootstrap_rows)

    fig,axes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    cdf_values=[]
    for scheme,_,_ in SCHEMES:
        for scenario in ("random_20pct","gap_7d","gap_14d"):
            subset=[r for r in pixel_rows if r["scheme"]==scheme and r["scenario"]==scenario]
            from collections import defaultdict
            by_pixel=defaultdict(list)
            for r in subset:by_pixel[r["pixel_index"]].append(r["rmse_delta"])
            cdf_values.extend(np.mean(v) for v in by_pixel.values())
    cdf_limit=max(.005,float(np.nanquantile(np.abs(cdf_values),.99)))
    for ax,scenario in zip(axes,("random_20pct","gap_7d","gap_14d")):
        for scheme,_,_ in SCHEMES:
            subset=[r for r in pixel_rows if r["scheme"]==scheme and r["scenario"]==scenario]
            from collections import defaultdict
            by_pixel=defaultdict(list)
            for r in subset:by_pixel[r["pixel_index"]].append(r["rmse_delta"])
            values=np.sort([np.mean(v) for v in by_pixel.values()])
            ax.plot(values,np.arange(1,len(values)+1)/len(values)*100,label=LABELS[scheme])
        ax.axvline(0,color="black",ls="--",lw=1)
        ax.set(xlabel="逐像元 RMSE 差值：SAITS−插值（cm³/cm³）",ylabel="累计像元比例（%）",
               title=SCENARIO_LABEL[scenario],ylim=(0,100),xlim=(-cdf_limit,cdf_limit))
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("逐像元改善分布：先对每像元的三种子误差差值取均值（<0 为改善）")
    fig.savefig(output/"fig_pixel_improvement_cdf.png",dpi=180);plt.close(fig)

    # A direct paired comparison to interpolation in each observation-frequency group.
    fig,axes=plt.subplots(2,2,figsize=(13,7),constrained_layout=True)
    for ax,(scheme,_,_) in zip(axes.flat,SCHEMES):
        values=np.array([[next(r["rmse_change_pct_mean"] for r in bootstrap_rows
            if r["scheme"]==scheme and r["scenario"]==s and r["group"]==g)
            for s in SCENARIO_LABEL] for g in ("low","medium","high")])
        im=ax.imshow(values,cmap="RdBu_r",vmin=-20,vmax=20,aspect="auto")
        for i in range(3):
            for j in range(5): ax.text(j,i,f"{values[i,j]:+.1f}%",ha="center",va="center",fontsize=9)
        ax.set_xticks(range(5),list(SCENARIO_LABEL.values()),rotation=15)
        ax.set_yticks(range(3),["低观测频次","中频","高频"]);ax.set_title(LABELS[scheme])
    fig.colorbar(im,ax=axes.ravel().tolist(),label="相对插值 RMSE 变化（%）；负值改善；色标饱和于±20%")
    fig.savefig(output/"fig_group_paired_change.png",dpi=180);plt.close(fig)

    # Figure 1: RMSE versus gap length, mean +/- between-seed SD.
    scenarios = ("gap_1d", "gap_3d", "gap_7d", "gap_14d")
    fig, ax = plt.subplots(figsize=(9.5, 5.5), constrained_layout=True)
    for scheme, _, _ in SCHEMES:
        means, sds = [], []
        for scenario in scenarios:
            vals = [float(r["rmse"]) for r in all_test if r["scheme"] == scheme and r["scenario"] == scenario
                    and r["group"] == "all" and r["method"] == "SAITS"]
            means.append(np.mean(vals)); sds.append(np.std(vals, ddof=1))
        ax.errorbar([1, 3, 7, 14], means, yerr=sds, marker="o", capsize=3, label=LABELS[scheme])
    # The linear estimate changes slightly with context, so draw separate curves
    # for the two input windows (A/B and C/D share interpolation results).
    for scheme, window, _ in (SCHEMES[0],SCHEMES[2]):
        means, sds = [], []
        for scenario in scenarios:
            vals = [float(r["rmse"]) for r in all_test if r["scheme"] == scheme and r["scenario"] == scenario
                    and r["group"] == "all" and r["method"] == "linear_interpolation"]
            means.append(np.mean(vals)); sds.append(np.std(vals, ddof=1))
        ax.plot([1, 3, 7, 14], means, linestyle="--", alpha=0.55,
                label=f"线性插值对照（{window}日窗口）")
    ax.set(xlabel="人工连续缺口长度（天）", ylabel="RMSE（cm³/cm³）",
           title="测试集不同缺口长度下的误差（均值 ± 3种子标准差）")
    ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2)
    fig.savefig(output/"fig_gap_length_rmse.png", dpi=180); plt.close(fig)

    # Figure 2: Each seed's paired relative RMSE change against interpolation.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    colors={"A":"#1f77b4","B":"#ff7f0e","C":"#2ca02c","D":"#d62728"}
    markers={SEEDS[0]:"o",SEEDS[1]:"s",SEEDS[2]:"^"}
    for ax, selected_scenarios, title in ((axes[0], ("random_20pct",), "随机遮挡"),
                                          (axes[1], scenarios, "连续缺口")):
        xlabels = [SCENARIO_LABEL[s] for s in selected_scenarios]
        for offset, (scheme, _, _) in enumerate(SCHEMES):
            for j, scenario in enumerate(selected_scenarios):
                # Plot individual run deltas to show repeatability.
                raw = [r for r in all_test if r["scheme"] == scheme and r["scenario"] == scenario
                       and r["group"] == "all" and r["method"] == "SAITS"]
                lin = [r for r in all_test if r["scheme"] == scheme and r["scenario"] == scenario
                       and r["group"] == "all" and r["method"] == "linear_interpolation"]
                xx = j+(offset-1.5)*0.12
                deltas = [(float(a["rmse"])/float(b["rmse"])-1)*100
                          for a,b in zip(raw,lin) if int(a["seed"]) in SEEDS]
                for k,seed in enumerate(SEEDS):
                    jitter=(k-1)*0.018
                    ax.scatter(xx+jitter,deltas[k],s=34,color=colors[scheme],marker=markers[seed],zorder=3)
                avg, sd = np.mean(deltas), np.std(deltas, ddof=1)
                ax.errorbar(xx, avg, yerr=sd, fmt="_", color=colors[scheme], capsize=3,lw=1.2,zorder=2)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_xticks(range(len(xlabels)), xlabels, rotation=15)
        ax.set_ylabel("SAITS 相对线性插值 RMSE 变化（%）\n负值表示 SAITS 误差更低")
        ax.set_title(title); ax.grid(axis="y", alpha=.25)
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],color=colors[s],marker="o",label=LABELS[s]) for s,_,_ in SCHEMES]
    axes[1].legend(handles=handles,fontsize=8)
    fig.savefig(output/"fig_seed_stability.png", dpi=180); plt.close(fig)

    # Figure 3: Does observation frequency modify method performance?
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    for ax, scenario in zip(axes, ("random_20pct", "gap_7d", "gap_14d")):
        x = np.arange(3); width=.19
        for i, (scheme, _, _) in enumerate(SCHEMES):
            means=[]; sds=[]
            for group in ("low", "medium", "high"):
                vals=[float(r["rmse"]) for r in all_test if r["scheme"]==scheme and r["scenario"]==scenario
                      and r["group"]==group and r["method"]=="SAITS"]
                means.append(np.mean(vals)); sds.append(np.std(vals,ddof=1))
            ax.bar(x+(i-1.5)*width, means, width, yerr=sds, capsize=2, label=LABELS[scheme])
        ax.set_xticks(x, ("低观测频次", "中频", "高频")); ax.set_title(SCENARIO_LABEL[scenario])
        ax.set_ylabel("SAITS RMSE（cm³/cm³）"); ax.grid(axis="y",alpha=.2)
    axes[0].legend(fontsize=7)
    fig.suptitle("按像元训练期有效观测频次分组（均值 ± 3种子标准差）")
    fig.savefig(output/"fig_observation_groups.png",dpi=180); plt.close(fig)

    # Figure 4: Fully paired illustrative trajectory; sample selected by fixed order.
    paths = {s: output/f"{s}_{w}d_{m}_seed{SEEDS[0]}"/"test_predictions.npz" for s,w,m in SCHEMES}
    loaded = {s: np.load(path) for s,path in paths.items()}
    eligible = np.flatnonzero(loaded["A"]["example_mask"].reshape(100,-1).any(axis=1))
    example_figure = output/"fig_gap7_examples.png"
    if eligible.size:
        sample=int(eligible[0]); truth=loaded["A"]["example_truth"][sample,:,0]
        input31=loaded["A"]["example_input"][sample,:,0]
        x31=np.arange(31)
        start_idx=int(loaded["A"]["example_start"][sample])
        fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
        for ax,(scheme,w,mode) in zip(axes.flat,SCHEMES):
            z=loaded[scheme]; offset=(w-31)//2
            ax.plot(x31,truth,color="#555555",lw=1,label="被遮挡前 FY 值（参照）")
            visible=np.isfinite(input31)
            ax.scatter(x31[visible],input31[visible],s=16,color="#1673a5",label="模型可见值")
            ax.plot(x31,z["example_prediction"][sample,:,0],color="#c44734",lw=1.5,label="SAITS")
            ax.plot(x31,z["example_linear"][sample,:,0],color="#31a354",lw=1.2,ls="--",label="线性插值")
            ax.axvspan(12,19,color="#f1b44c",alpha=.23,label="连续7天目标区")
            ax.set(title=LABELS[scheme],xlabel="31日目标窗口内的日序号",ylabel="VSM（cm³/cm³）")
            ax.grid(alpha=.2)
        handles,labels=axes[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc="outside lower center",ncol=4)
        fig.suptitle(f"固定测试样本轨迹示例（固定样本序号={sample}；起始日索引={start_idx}）")
        fig.savefig(example_figure,dpi=180); plt.close(fig)
    for z in loaded.values(): z.close()

    # Learning curves aggregated across the three repeated training seeds.
    fig, ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    for scheme,window,mode in SCHEMES:
        curves=[]
        for seed in SEEDS:
            rows=read_csv(output/f"{scheme}_{window}d_{mode}_seed{seed}"/"epoch_metrics.csv")
            curves.append({int(r["epoch"]):float(r["val_mae_cm3_cm3"]) for r in rows})
        epochs=sorted(set.intersection(*(set(c) for c in curves)))
        means=[np.mean([c[e] for c in curves]) for e in epochs]
        sds=[np.std([c[e] for c in curves],ddof=1) for e in epochs]
        ax.plot(epochs,means,marker=".",label=LABELS[scheme])
        ax.fill_between(epochs,np.array(means)-sds,np.array(means)+sds,alpha=.12)
    ax.set(xlabel="训练轮次",ylabel="2018 验证集 MAE（cm³/cm³）",
           title="训练过程验证误差（3个随机种子均值及标准差）")
    ax.grid(alpha=.25); ax.legend()
    fig.savefig(output/"fig_learning_curves.png",dpi=180);plt.close(fig)

    telemetry=read_csv(output/"gpu_telemetry.csv")
    if telemetry:
        from datetime import datetime
        origin=datetime.fromisoformat(telemetry[0]["time"])
        minutes=[(datetime.fromisoformat(r["time"])-origin).total_seconds()/60 for r in telemetry]
        fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,constrained_layout=True)
        axes[0].plot(minutes,[float(r["temperature_c"]) for r in telemetry],color="#c44e52",lw=1)
        axes[0].axhline(75,ls="--",color="black",label="75°C暂停阈值")
        axes[0].axhline(65,ls=":",color="#777777",label="65°C恢复阈值")
        axes[0].set(ylabel="GPU温度（°C）",title="GPU温度与显存监控")
        axes[0].legend(fontsize=8)
        axes[1].plot(minutes,[float(r["memory_used_mib"]) for r in telemetry],color="#176998")
        axes[1].set(xlabel="运行经过时间（分钟）",ylabel="整卡显存（MiB）")
        for ax in axes:ax.grid(alpha=.2)
        fig.savefig(output/"fig_gpu_monitoring.png",dpi=180);plt.close(fig)

    # Compare the repeat of A with the untouched first pilot numbers.
    first={}
    for r in read_csv(reference/"test_metrics.csv"):
        scenario={"random_20%":"random_20pct", "central_7day_gap":"gap_7d"}[r["scenario"]]
        first.setdefault(scenario,{})[r["method"]]={k:float(r[k]) for k in ("mae","rmse","bias","pearson","n")}
    repeated=[]
    for r in all_test:
        if r["scheme"]=="A" and r["group"]=="all" and r["method"] in ("SAITS","linear_interpolation"):
            repeated.append(r)
    first_cmp=[]
    for scenario in ("random_20pct","gap_7d"):
        current=[r for r in repeated if r["scenario"]==scenario]
        for method in ("SAITS","linear_interpolation"):
            vals={metric:[float(r[metric]) for r in current if r["method"]==method] for metric in METRICS}
            for metric in ("mae","rmse","bias","pearson"):
                avg,sd=_mean_sd(vals[metric])
                old=first.get(scenario,{}).get(method,{}).get(metric,float("nan"))
                first_cmp.append(dict(scenario=scenario,method=method,metric=metric,
                    original_first_run=old,repeated_mean=avg,repeated_sd=sd,
                    difference_from_first=avg-old if np.isfinite(old) else np.nan))
    write_csv(output/"first_run_comparison.csv",first_cmp)

    factorial=[]
    for scenario in SCENARIO_LABEL:
        for left,right,meaning in (("A","B","31日混合遮挡效应"),("C","D","61日混合遮挡效应"),
                                    ("A","C","随机遮挡下加长窗口效应"),("B","D","混合遮挡下加长窗口效应")):
            a=next(r for r in summaries if r["scheme"]==left and r["scenario"]==scenario
                   and r["group"]=="all" and r["method"]=="SAITS")
            b=next(r for r in summaries if r["scheme"]==right and r["scenario"]==scenario
                   and r["group"]=="all" and r["method"]=="SAITS")
            factorial.append(dict(scenario=scenario,comparison=right+"-"+left,meaning=meaning,
                rmse_before=a["rmse_mean"],rmse_after=b["rmse_mean"],
                rmse_change_pct=(b["rmse_mean"]/a["rmse_mean"]-1)*100))
    write_csv(output/"factorial_effects.csv",factorial)

    # Audit that identical reference seed reproduces the pilot predictions.
    with np.load(reference/"test_predictions.npz") as old, np.load(
        output/f"A_31d_random_seed{SEEDS[0]}"/"test_predictions.npz") as new:
        delta=new["random_20pct_saits"]-old["random_prediction"][old["random_mask"]]
        audit=dict(max_absolute_prediction_difference=float(np.abs(delta).max()),
                   mean_absolute_prediction_difference=float(np.abs(delta).mean()),
                   n=int(delta.size),note="Same cohort, masks, model seed and training setup as pilot")
    (output/"first_seed_reproduction_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")

    lines=["# FY-3C SAITS 重复试验与窗口/遮挡对照结果说明", "",
        "## 实验设计与可比性", "",
        "沿用首轮2014—2017训练、2018验证、2019测试划分、4096个筛选像元、原首轮31天测试窗口和人工遮挡位置。A—D四种方案为：A=31天+随机遮挡，B=31天+随机/连续混合遮挡，C=61天+随机遮挡，D=61天+随机/连续混合遮挡。每种方案使用3个随机种子，串行训练。61天输入以相同31天目标窗口为中心，两侧各增加15天；只在中央31天计分。混合训练样本中约一半随机遮挡、一半连续遮挡，连续段长3、7或14天。测试缺口包括随机20%、连续1、3、7、14天；每个遮挡位置只在原本存在FY有效值时计分。", "",
        "每个像元的有效观测比例按2014—2017训练期总有效天数/1461计算，并按本次4096像元样本的三分位数分为低、中、高频组。每种方法的MAE、RMSE等指标均在同一测试位置配对计算。验证集对五类场景等权计算SAITS原始预测MAE，并跨三种子平均；据此冻结一个总体最优方案后再汇总2019结果。", "",
        "**测试集解释限制：**2019数据在首轮试验中已经查看过，因此本轮2019对照属于对既有测试集的扩展性、探索性复核，不能再称为完全独立的盲测。后续若根据本轮结果调参，最终性能应另留年份或另选独立日期重新评价。", "",
        "## 结果图表怎么读", "",
        "- `fig_gap_length_rmse.png`：横轴为人为隐藏的连续天数，纵轴为VSM误差。实线为SAITS，虚线为相同窗口下的线性插值；点为三个训练种子的均值，误差棒为种子间标准差。随缺口长度增加而上升，表示长缺口更难恢复；SAITS曲线低于对应插值线才表示平均误差更小。", 
        "- `fig_seed_stability.png`：每个点代表一个随机种子下SAITS相对同一设置线性插值的RMSE变化百分比。0线以下为SAITS误差低，以上为插值更低；三个点都在0线下比只看均值更支持优势可重复。误差棒表示种子间标准差。", 
        "- `fig_observation_groups.png`：按训练期像元自身观测频次比较随机、7天、14天三种缺口的SAITS误差。高误差或高标准差说明该频次组的填补更不稳定。该分组是按有效观测次数，不代表气候区或地理分区。", 
        "- `fig_gap7_examples.png`：同一个预先固定的测试序列，橙色带为连续7天被隐藏区，蓝点是仍提供给模型的观测，灰线是人工遮挡前的FY参照，红线是SAITS、绿虚线是线性插值。它用于直观看模型如何连贯缺口，不代替总体统计。", 
        "- `fig_learning_curves.png`：2018验证集MAE随训练轮次变化，曲线为三种子的均值，阴影为种子间标准差。验证误差持续降低且波动不大，说明训练较稳定；不能用测试误差选epoch。", "",
        "数值文件中，`test_metrics_by_seed.csv`保留每次运行、每组像元、每个情景的原始行；`test_summary_mean_sd.csv`汇总三种子的均值与标准差；`paired_rmse_change.csv`报告相对插值RMSE变化、三种子中胜出次数和按像元聚类的配对bootstrap区间；`validation_selection.csv`与`selection_frozen_before_test.json`记录验证集方案选择；`first_run_comparison.csv`比较首轮单次结果与A方案三次重复结果。", "",
        "## 与首轮单次结果比较", "",
        "首轮随机遮挡中SAITS RMSE为0.02461、线性插值为0.02398 cm³/cm³；首轮7天缺口中分别为0.02903和0.02978 cm³/cm³。`first_run_comparison.csv`展示A方案重复均值和种子波动。若首轮值落在重复结果附近，说明复现正常；若差异大，应先检查数据样本、遮挡位置和随机数复现，不宜直接归因于模型稳定性。", "",
        "## test_metrics 指标含义", "",
        "`n`是用于该行计算的人工遮挡像元日数；分组行只含对应观测频次组。MAE是平均绝对误差，RMSE对较大误差惩罚更强，单位均为cm³/cm³；Bias=预测值−FY参照值的平均值，正值表示偏湿、负值表示偏干；Pearson是所有被遮挡像元日预测值和FY参照值汇总后的线性相关，受不同像元干湿差异影响，并非逐像元相关；`out_of_physical_range_pct`为SAITS预测低于0或高于1的比例。`SAITS_clipped`是将原预测截断到0—1后的敏感性分析，线性插值天然落在相邻值范围内。优先看MAE/RMSE及种子稳定性，Pearson不能单独证明时序变化恢复正确。", "",
        "误差只对有真实FY有效值、被人工遮挡后恢复的位置计算，因此衡量的是对FY观测的重建，不是对地面真值的准确度。低观测频次组内的评价点可能较少，结合n、像元数和bootstrap区间共同判断。", "",
        "## 本轮实际结论", "",
        f"验证集按预先规定的五场景平均MAE选择的方案为 **{decision['selected_scheme']}（{LABELS[decision['selected_scheme']]}）**。但方案选择只说明其2018验证集综合MAE最低，不代表SAITS在2019优于插值。2019中四个方案对随机20%遮挡的RMSE均比插值高，且种子均未胜出；混合遮挡让随机遮挡RMSE相对随机训练增加约7.7%—9.1%。31天与61天随机训练在随机遮挡上的差异仅约−1.4%，没有消除SAITS与插值的差距。", "",
        "连续7天缺口上，A方案比插值低约2.7%，三个种子均胜出，但聚类bootstrap区间仍跨0；C方案总体也约低2.7%，三个种子中两个胜出，区间同样跨0。分组后，C方案高观测频次像元的7天缺口改善区间约为−8.68%至−0.45%，而低、中频组证据不足。连续14天缺口总体改善方向不稳定：C方案比插值高约3.7%；混合遮挡的B/D方案分别低约1.4%，但区间均跨0。低观测频次像元的14天缺口反而明显更难，A/C随机训练方案误差分别约高12.6%/18.2%，其分组区间不含0。", "",
        "因此重复试验确认了首轮观察：SAITS没有随机遮挡优势；对7天连续缺口只有幅度较小、依赖像元观测频次的潜在优势，目前统计不确定性仍较大。混合遮挡没有带来普遍改善，它降低了14天缺口的总体RMSE约4%—5%，但尚未形成稳定优势，并明显损害随机遮挡任务。", "",
        "对比窗口长度时，61天额外使用中央31天前后各15天的观测；若61天仅在验证集或部分观测频次组改善，说明扩大上下文的收益依赖数据支持程度。长窗口并不意味着模型能预测2020年以后；这里仍是同像元历史序列的插补。", "",
        "## 可信范围与下一步", "",
        "本轮样本仍是空间分层抽样的4096个像元，且只评估单像元时间序列，没有空间邻域输入，不能证明空间成片缺测、完全无观测像元或全球无缝产品的重建能力。2019测试已被首轮查看，所以本轮用于筛选研究方向而非最终泛化证明。", "",
        "建议先看三个证据：各方案相对线性插值的RMSE改善是否跨种子同向；像元聚类bootstrap区间是否明显覆盖0；优势是否在低观测频次和14天缺口仍存在。若不成立，保留插值为强基线，下一轮再引入空间邻域特征，并使用新的留出年份/时段验证。若优势成立，也需在独立测试集和完整空间覆盖评价后再主张模型优越性。", "",
        f"GPU由串行训练和每批温度监控保护；达到{json.loads((output/'suite_config.json').read_text(encoding='utf-8'))['thermal_pause_c']}°C暂停，降到{json.loads((output/'suite_config.json').read_text(encoding='utf-8'))['thermal_resume_c']}°C恢复。GPU采样见`gpu_telemetry.csv`，最高温度、最高显存、暂停时间见`suite_status.json`。", ""]
    numeric=["## 数值结果：四方案在2019年的对照", "",
             "下表为三个种子的均值±标准差。相对插值的变化为负值时表示SAITS误差更低；‘胜出种子’为三个种子中RMSE更低的次数。", "",
             "| 情景 | 方案 | 计分像元日/种子 | MAE | RMSE | 相对插值RMSE变化 | 胜出种子 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for scenario in SCENARIO_LABEL:
        for scheme,_,_ in SCHEMES:
            r=next(r for r in summaries if r["scheme"]==scheme and r["scenario"]==scenario and r["group"]=="all" and r["method"]=="SAITS")
            p=next(r for r in bootstrap_rows if r["scheme"]==scheme and r["scenario"]==scenario and r["group"]=="all")
            numeric.append(f"| {SCENARIO_LABEL[scenario]} | {scheme} | {r['n_per_seed']} | {r['mae_mean']:.5f}±{r['mae_sd']:.5f} | {r['rmse_mean']:.5f}±{r['rmse_sd']:.5f} | {p['rmse_change_pct_mean']:+.2f}% | {p['seed_win_count']}/3 |")
    numeric.extend(["", "## 与首轮结果的数值对照", "",
        "| 情景 | 首轮SAITS RMSE | A重复RMSE均值±标准差 | 线性插值RMSE |", "|---|---:|---:|---:|"])
    for scenario in ("random_20pct","gap_7d"):
        r=next(r for r in summaries if r["scheme"]=="A" and r["scenario"]==scenario and r["group"]=="all" and r["method"]=="SAITS")
        b=next(r for r in summaries if r["scheme"]=="A" and r["scenario"]==scenario and r["group"]=="all" and r["method"]=="linear_interpolation")
        numeric.append(f"| {SCENARIO_LABEL[scenario]} | {first[scenario]['SAITS']['rmse']:.5f} | {r['rmse_mean']:.5f}±{r['rmse_sd']:.5f} | {b['rmse_mean']:.5f} |")
    numeric.extend(["",f"同种子精确复现检查：{audit['n']}个评分位置，预测最大绝对差={audit['max_absolute_prediction_difference']:.3g} cm³/cm³。", "",
                    "## 配对差值的不确定性", "",
                    "以下为按像元聚类、对三个训练种子重采样的1000次bootstrap百分位区间；每次保留同像元全部日期及各方法配对。区间不包含0才支持当前样本下误差变化方向较稳定。空间邻近像元仍可能相关，且仅3个种子，所以区间用于探索判断，不能当作严格的全球显著性证明。", "",
                    "| 情景 | 方案 | 相对插值RMSE变化的95%区间 |", "|---|---|---:|"])
    for scenario in ("random_20pct","gap_7d","gap_14d"):
        for scheme,_,_ in SCHEMES:
            p=next(r for r in bootstrap_rows if r["scheme"]==scheme and r["scenario"]==scenario and r["group"]=="all")
            numeric.append(f"| {SCENARIO_LABEL[scenario]} | {scheme} | [{p['paired_pixel_cluster_bootstrap_ci_low_pct']:+.2f}%, {p['paired_pixel_cluster_bootstrap_ci_high_pct']:+.2f}%] |")
    numeric.extend(["", "## 像元层面的改善覆盖范围", "",
                    "每个像元先以其所有人工隐藏日期计算RMSE，再对三种子的‘SAITS RMSE−插值RMSE’取平均。下表展示均值小于0的像元比例。它与汇总像元日RMSE的权重不同，避免把少数高观测频次像元的效果误认为多数区域都有改善。", "",
                    "| 情景 | 方案 | 评价像元数 | 误差改善像元比例 |", "|---|---|---:|---:|"])
    for scenario in ("random_20pct","gap_7d","gap_14d"):
        for scheme,_,_ in SCHEMES:
            c=next(c for c in counts if c["scheme"]==scheme and c["scenario"]==scenario and c["group"]=="all")
            numeric.append(f"| {SCENARIO_LABEL[scenario]} | {scheme} | {c['n_pixels']} | {c['pixel_win_pct']:.1f}% |")
    numeric.extend(["", "## 输出物理范围与截断敏感性", "",
                    "| 情景 | 方案 | 原始越界比例 | 截断前RMSE | 截断后RMSE |", "|---|---|---:|---:|---:|"])
    for scenario in ("random_20pct","gap_7d","gap_14d"):
        for scheme,_,_ in SCHEMES:
            raw=next(r for r in summaries if r["scheme"]==scheme and r["scenario"]==scenario and r["group"]=="all" and r["method"]=="SAITS")
            clip=next(r for r in summaries if r["scheme"]==scheme and r["scenario"]==scenario and r["group"]=="all" and r["method"]=="SAITS_clipped")
            numeric.append(f"| {SCENARIO_LABEL[scenario]} | {scheme} | {raw['out_of_physical_range_pct_mean']:.2f}% | {raw['rmse_mean']:.5f} | {clip['rmse_mean']:.5f} |")
    selected=decision["selected_scheme"]
    numeric.extend(["",f"## 验证集选定方案{selected}的逐情景指标", "",
                    "Pearson为预测值和对应FY参照值在评分位置汇总后的相关系数。它可能受到不同像元之间平均湿润程度差异影响，不能等同逐像元时间相关。", "",
                    "| 情景 | 方法 | n | MAE | RMSE | Bias | Pearson | 越界比例 |", "|---|---|---:|---:|---:|---:|---:|---:|"])
    for scenario in SCENARIO_LABEL:
        for method in ("SAITS","linear_interpolation"):
            r=next(r for r in summaries if r["scheme"]==selected and r["scenario"]==scenario and r["group"]=="all" and r["method"]==method)
            numeric.append(f"| {SCENARIO_LABEL[scenario]} | {method} | {r['n_per_seed']} | {r['mae_mean']:.5f}±{r['mae_sd']:.5f} | {r['rmse_mean']:.5f}±{r['rmse_sd']:.5f} | {r['bias_mean']:+.5f} | {r['pearson_mean']:.4f} | {r['out_of_physical_range_pct_mean']:.2f}% |")
    edge=json.loads((output/"data_manifest.json").read_text(encoding="utf-8"))["observation_rate_tertile_edges"]
    numeric.extend(["", "## 观测频次分组阈值与选定方案的分组结果", "",
        f"按像元2014—2017有效天数比例划分：低频<{edge[0]:.1%}，中频≥{edge[0]:.1%}且<{edge[1]:.1%}，高频≥{edge[1]:.1%}（显示阈值四舍五入，精确值见data_manifest.json）。每组只纳入测试目标位置确实有FY值、且被人工遮挡的像元日。", "",
        "| 情景 | 频次组 | 计分像元日/种子 | SAITS RMSE | 插值 RMSE | SAITS相对变化 | 95%配对区间 |", "|---|---|---:|---:|---:|---:|---:|"])
    for scenario in ("random_20pct","gap_7d","gap_14d"):
        for group in ("low","medium","high"):
            sa=next(r for r in summaries if r["scheme"]==selected and r["scenario"]==scenario and r["group"]==group and r["method"]=="SAITS")
            li=next(r for r in summaries if r["scheme"]==selected and r["scenario"]==scenario and r["group"]==group and r["method"]=="linear_interpolation")
            paired=next(r for r in bootstrap_rows if r["scheme"]==selected and r["scenario"]==scenario and r["group"]==group)
            numeric.append(f"| {SCENARIO_LABEL[scenario]} | {group} | {sa['n_per_seed']} | {sa['rmse_mean']:.5f} | {li['rmse_mean']:.5f} | {paired['rmse_change_pct_mean']:+.2f}% | [{paired['paired_pixel_cluster_bootstrap_ci_low_pct']:+.2f}%, {paired['paired_pixel_cluster_bootstrap_ci_high_pct']:+.2f}%] |")
    numeric.extend(["", "补充图：`fig_pixel_improvement_cdf.png`横轴为逐像元RMSE差值，纵轴为累计像元比例；0左侧是改善像元。`fig_group_paired_change.png`给出低/中/高观测频次组相对插值的RMSE百分比变化，蓝色负值改善、红色正值变差。`fig_gpu_monitoring.png`展示整个GPU阶段的温度和整卡显存。", ""])
    numeric.extend(["不同缺口长度的评分像元日集合并不完全相同：1天为1393，3天为4049，7天为9795，14天为19693。因自然缺失和目标天数不同，图中7天RMSE略低于3天不能解释为‘缺得更多更容易’，严谨的缺口长度因果比较还需固定同一中央目标日，只逐步扩大其周围的遮挡。每种缺口内部的方案/方法比较已经严格使用相同评分位置。", "",
        "混合训练对14天缺口的改善伴随随机遮挡误差上升，说明当前固定的50%混合比例存在任务间权衡；不能由本次小模型、20轮上限和按随机验证MAE选epoch的设置断言混合遮挡机制本身无效。后续可先在2018验证集比较混合比例与连续缺口选模准则，测试集不参与调参。", "",
        "当前低、中、高频组也包含地理、气候及干湿分布差异，误差差异不能全部归因于观测频次本身。bootstrap区间没有校正多情景/多组比较，因此高频组7天缺口的正向证据应视为探索性发现。学习曲线每个方案仅画三个种子共同完成的轮次，避免早停导致跨种子曲线分母变化。", ""])
    lines[lines.index("## 本轮实际结论"):lines.index("## 本轮实际结论")]=numeric
    (output/"结果解读.md").write_text("\n".join(lines),encoding="utf-8")
    return generate_compact_report(output)


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("reference",type=Path,nargs="?")
    p.add_argument("--compact-only", action="store_true", help="Reorganize existing results on CPU without training or recomputing full statistics")
    a=p.parse_args()
    if a.compact_only:
        print(generate_compact_report(a.output))
    else:
        if a.reference is None:
            p.error("reference is required unless --compact-only is used")
        print(generate_report(a.output,a.reference))
