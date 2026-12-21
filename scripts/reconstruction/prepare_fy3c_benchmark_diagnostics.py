"""Run A1 orbit checks or prepare the fixed A2a mask-transplant scene."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

import numpy as np

from fy3c_benchmark_protocol import CENTER, OUTPUT, PATCHES, REFERENCE, ROOT, SCENES, masked

sys.path.insert(0, str(ROOT / "scripts/exploration"))
from plot_fy3c_vsm_overview import discover_files, read_day


SEED = 20261202
MIN_VISIBLE = 5


def orbit_report(output, data_root, coords, dates, scenes, truth):
    points = np.unique(np.concatenate(list(scenes.values()))[:, 1:], axis=0)
    pixel_ids, day_ids = points.T
    orbits = np.full((len(points), 2), np.nan)
    files = discover_files(data_root, {2018})
    for day in np.unique(day_ids):
        where = day_ids == day
        a, d, combined = read_day(files[date.fromisoformat(dates[day])])[0]
        rows, cols = coords[pixel_ids[where]].T
        orbits[where, 0] = a[rows, cols]
        orbits[where, 1] = d[rows, cols]
        np.testing.assert_allclose(
            combined[rows, cols], truth[day, pixel_ids[where]], atol=1e-6, rtol=0,
        )
    lookup = {tuple(point): i for i, point in enumerate(points)}
    lines = [
        "# A1｜2018 年评分点的升降轨差异",
        "",
        "沿用原七个场景的固定评分索引，逐日从 HDF 解码升轨与降轨值，"
        "并逐点核对重算的合成值与缓存真值。分场景按评分记录计数，总体按像元日去重。",
        "",
        "| 场景 | 评分数 | 双轨有效 | 仅升轨 | 仅降轨 | A−D 平均偏差 | RMSD | 绝对差 P50 / P90 / P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    groups = {name: orbits[[lookup[tuple(point)] for point in index[:, 1:]]]
              for name, index in scenes.items()}
    groups["总体（去重）"] = orbits
    for name, values in groups.items():
        a, d = values.T
        av, dv = np.isfinite(a), np.isfinite(d)
        if not (av | dv).all():
            raise ValueError(f"Missing original observation in {name}")
        diff = (a - d)[av & dv]
        with_both = len(diff)
        rmsd = np.sqrt(np.mean(diff**2))
        quartiles = " / ".join(f"{q:.5f}" for q in np.percentile(np.abs(diff), [50, 90, 95]))
        lines.append(
            f"| {name} | {len(values):,} | {with_both:,} | {np.count_nonzero(av & ~dv):,} | "
            f"{np.count_nonzero(dv & ~av):,} | {diff.mean():.5f} | {rmsd:.5f} | {quartiles} |"
        )
    centered = float(diff.std())
    lines += [
        "",
        "差值指标单位为 cm³/cm³。条件性噪声估算采用总体双轨点。假设两轨观测同一真实值，"
        "且误差独立、等方差、零均值，则合成值的噪声 RMSE 约为 RMSD/2，单轨约为 RMSD/√2。"
        "另假定高斯误差时，参考 MAE 约为 RMSE×√(2/π)。",
        "",
        f"- 双轨合成参考 RMSE **{rmsd/2:.5f}**，参考 MAE **{rmsd/2*np.sqrt(2/np.pi):.5f}**。",
        f"- 单轨在同一假设下的参考 RMSE **{rmsd/np.sqrt(2):.5f}**，参考 MAE "
        f"**{rmsd/np.sqrt(np.pi):.5f}**。这个折算由双轨点推导，单轨有效组缺少同日配对。",
        f"- 去均值后的 A−D 标准差为 **{centered:.5f}**。过境时差、反演偏差和误差相关性"
        "都会影响上述折算，因此它只能作为观测差异的量级参考。",
    ]
    report = "\n".join(lines) + "\n"
    (output / "core_results/A1_升降轨差异.md").write_text(report, encoding="utf-8")
    print(report)


def transplant_masks(windows, rows, pixels, starts):
    rng = np.random.default_rng(SEED)
    natural_missing = ~np.isfinite(windows[rows])
    missing_center = natural_missing[:, :, CENTER]
    targets, donors = [], []
    eligible_pairs = 0
    for i, row in enumerate(rows):
        observed = ~missing_center[i]
        hidden = np.count_nonzero(missing_center & observed, axis=1)
        candidates = np.flatnonzero(
            (pixels[rows] != pixels[row]) & (starts[rows] != starts[row])
            & (hidden >= 1) & (observed.sum() - hidden >= MIN_VISIBLE)
        )
        eligible_pairs += len(candidates)
        if len(candidates):
            targets.append(i)
            donors.append(rng.choice(candidates))
    if not targets:
        raise ValueError("No eligible mask-transplant targets")
    return rows[targets], rows[donors], natural_missing[donors], eligible_pairs


def transplant_report(output, rows, pixels, starts, windows, base_scenes):
    target_rows, donor_rows, remove, eligible_pairs = transplant_masks(windows, rows, pixels, starts)
    visible, score = masked(windows[target_rows], remove)
    np.testing.assert_array_equal(remove, ~np.isfinite(windows[donor_rows]))
    assert np.all(pixels[target_rows] != pixels[donor_rows])
    assert np.all(starts[target_rows] != starts[donor_rows])
    assert np.all(np.isfinite(visible[:, :, CENTER]).sum(axis=1) >= MIN_VISIBLE)
    assert np.all(score.sum(axis=1) > 0)
    assert np.isnan(visible[:, :, CENTER][score]).all()
    sample, day = np.where(score)
    score_index = np.column_stack(
        (target_rows[sample], pixels[target_rows[sample]], starts[target_rows[sample]] + day)
    )
    neighbors = np.isfinite(np.delete(visible, CENTER, axis=2)).sum(axis=2)[score]
    counts = np.bincount(neighbors, minlength=25)
    eligible_pair_space = sum(np.count_nonzero(
        (pixels[rows] != pixels[row]) & (starts[rows] != starts[row])) for row in rows)
    path = output / "details/mask_transplant_2018.npz"
    np.savez_compressed(
        path, seed=SEED, minimum_visible=MIN_VISIBLE, validation_rows=rows, target_rows=target_rows,
        donor_rows=donor_rows, remove=remove, score_index=score_index,
        visible_neighbor_count=neighbors,
    )
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["remove"], remove)
        np.testing.assert_array_equal(saved["score_index"], score_index)
        np.testing.assert_array_equal(saved["donor_rows"], donor_rows)
    source_pixels = len(np.unique(score_index[:, 1]))
    gaps = len(score_index)
    lines = [
        "# A2a｜2018 年真实掩膜移植场景",
        "",
        "目标与供体均来自 2018 年训练侧验证缓存。每个目标从符合条件的供体中均匀随机抽取一个，"
        f"固定种子 {SEED}，要求供体来自不同像元、不同起始日。叠加供体 31×5×5 自然缺失掩膜后，"
        f"中心至少保留 {MIN_VISIBLE} 个观测，并至少隐藏 1 个原本有效的中心值。"
        "找不到合格供体的目标窗口从新增场景中剔除，原七个场景保持原索引。",
        "",
        f"- 目标窗口接受率 **{len(target_rows):,}/{len(rows):,}（{len(target_rows)/len(rows):.2%}）**。"
        f"不同像元且不同起始日的目标—供体组合中，{eligible_pairs:,}/{eligible_pair_space:,}"
        f"（{eligible_pairs/eligible_pair_space:.2%}）满足中心约束。",
        f"- 合计 **{gaps:,}** 个评分记录，对应 **{len(np.unique(score_index[:, 1:], axis=0)):,}**"
        f" 个独立像元日和 **{source_pixels:,}** 个目标像元。",
        f"- 评分点同日 5×5 邻域至少有一个可见邻居的比例为 **{(neighbors > 0).mean():.2%}**。",
        "",
        "| 同日可见邻居数 | 评分数 | 占比 |",
        "|---|---:|---:|",
    ]
    for label, n in zip(("0", "1–5", "6–23", "24"),
                        (counts[0], counts[1:6].sum(), counts[6:24].sum(), counts[24])):
        lines.append(f"| {label} | {n:,} | {n/gaps:.2%} |")
    dates = score_index[:, 2]
    lines += [
        "",
        f"新增场景的评分覆盖 {len(np.unique(dates))} 个日期。"
        "这些点在目标窗口中有可核对的原观测，支持率受缓存抽样和中心保留条件影响。",
        f"原七场景共有 {sum(map(len, base_scenes.values())):,} 条评分记录。",
        "",
        "复现文件位于 [mask_transplant_2018.npz](../details/mask_transplant_2018.npz)。"
        "`remove` 与 `target_rows` 按行对齐，`score_index` 三列为原缓存窗口行号、"
        "固定像元编号及全局日历索引。`visible_neighbor_count` 按评分行对齐。",
    ]
    report = "\n".join(lines) + "\n"
    (output / "core_results/A2a_真实掩膜移植.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("a1", "a2a"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    with np.load(args.output / "details/fixed_protocol_2018.npz", allow_pickle=False) as fixed:
        coords = fixed["coords"]
        rows = fixed["validation_rows"]
        scenes = {name: fixed[name + "_score_index"] for name in SCENES}
    with np.load(REFERENCE, allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["coords"], coords)
        if args.stage == "a1":
            orbit_report(args.output, args.data_root, coords, ref["dates"], scenes, ref["series"])
        else:
            with np.load(PATCHES, allow_pickle=False) as patches:
                windows = patches["patch_2018"]
            np.testing.assert_allclose(windows[:, :, CENTER], ref["core_2018"][:, :, 0],
                                       atol=1e-6, rtol=0)
            transplant_report(args.output, rows, ref["pixels_2018"], ref["starts_2018"], windows, scenes)


if __name__ == "__main__":
    main()
