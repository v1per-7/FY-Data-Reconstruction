"""Compare larger same-day anomaly neighborhoods on the fixed 2018 transplant."""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

import h5py
import numpy as np

from evaluate_fy3c_anomaly_baseline import TRANSPLANT, anomaly_baseline
from evaluate_fy3c_checkpoint_diagnostics import DRAWS, cluster_interval, save_report
from fy3c_benchmark_protocol import DAYS, OUTPUT, PATCHES, REFERENCE, ROOT
from prepare_fy3c_benchmark_diagnostics import discover_files
from run_fy3c_spatiotemporal_pilot import orbit_composite


RADII = (2, 5, 10)


def rebuild_windows(rows, pixels, starts, coords, dates, data_root):
    year_dates = [date.fromisoformat(day) for day in dates]
    positions = starts[rows, None] + np.arange(DAYS)
    if any(year_dates[i].year != 2018 for i in np.unique(positions)):
        raise ValueError("Expected all window dates to be in 2018")
    files = discover_files(data_root, {2018})
    outer = RADII[-1]
    offsets = np.arange(-outer, outer + 1)
    rr = coords[pixels[rows], 0, None, None] + offsets[None, :, None]
    cc = coords[pixels[rows], 1, None, None] + offsets[None, None, :]
    height, width = 586, 1383
    inside = (rr >= 0) & (rr < height) & (cc >= 0) & (cc < width)
    rr, cc = rr.clip(0, height - 1), cc.clip(0, width - 1)
    result = np.full((*positions.shape, len(offsets), len(offsets)), np.nan, np.float32)
    days = np.unique(positions)
    for step, day in enumerate(days, 1):
        path = files.get(year_dates[day])
        if path is not None:
            with h5py.File(path) as hdf:
                grid = orbit_composite(hdf)
            if grid.shape != (height, width):
                raise ValueError(f"Unexpected FY grid in {path}")
            sample, offset = np.where(positions == day)
            result[sample, offset] = np.where(inside[sample], grid[rr[sample], cc[sample]], np.nan)
        if step % 100 == 0 or step == len(days):
            print(f"2018 window dates processed: {step}/{len(days)}", flush=True)
    return result


def crop(windows, radius):
    outer = RADII[-1]
    take = slice(outer - radius, outer + radius + 1)
    return windows[:, :, take, take].reshape(*windows.shape[:2], -1)


def evaluate(output, data_root):
    details = output / "details"
    mean = json.loads((output / "config.json").read_text(encoding="utf-8"))["mean"]
    with (np.load(details / "mask_transplant_2018.npz", allow_pickle=False) as transplant,
          np.load(details / "anomaly_baseline_2018.npz", allow_pickle=False) as prior,
          np.load(REFERENCE, allow_pickle=False) as ref,
          np.load(PATCHES, allow_pickle=False) as patches):
        targets, donors, index = (transplant[key] for key in ("target_rows", "donor_rows", "score_index"))
        rows = np.unique(np.r_[targets, donors])
        pixels, starts = ref["pixels_2018"], ref["starts_2018"]
        rebuilt = rebuild_windows(rows, pixels, starts, ref["coords"], ref["dates"], data_root)
        original = patches["patch_2018"][rows]
        np.testing.assert_array_equal(crop(rebuilt, 2), original)
        target = rebuilt[np.searchsorted(rows, targets)]
        donor = rebuilt[np.searchsorted(rows, donors)]
        del rebuilt
        np.testing.assert_array_equal(~np.isfinite(crop(donor, 2)), transplant["remove"])
        outer = RADII[-1]
        center_truth = target[:, :, outer, outer]
        score = np.isfinite(center_truth) & ~np.isfinite(donor[:, :, outer, outer])
        sample, day = np.where(score)
        np.testing.assert_array_equal(
            np.column_stack((targets[sample], pixels[targets[sample]], starts[targets[sample]] + day)),
            index,
        )
        np.testing.assert_array_equal(index, prior[f"{TRANSPLANT}_score_index"])
        np.testing.assert_array_equal(center_truth[score], prior[f"{TRANSPLANT}_truth"])
        results = {"score_index": index, "truth": center_truth[score]}
        visible = np.where(np.isfinite(donor), target, np.nan)
        del donor, target
        for radius in RADII:
            patch = crop(visible, radius)
            center = patch.shape[2] // 2
            linear, anomaly, seen, usable = anomaly_baseline(patch, mean, center=center)
            linear = linear[score]
            np.testing.assert_array_equal(linear, prior[f"{TRANSPLANT}_linear"])
            if radius == 2:
                np.testing.assert_array_equal(anomaly[score], prior[f"{TRANSPLANT}_mean_anomaly"])
                np.testing.assert_array_equal(seen[score], prior[f"{TRANSPLANT}_visible_neighbor_count"])
                np.testing.assert_array_equal(usable[score], prior[f"{TRANSPLANT}_usable_neighbor_count"])
                results["linear"] = linear
            else:
                for name, counts in (("seen", seen), ("usable", usable)):
                    if np.any(counts[score] < results[f"{previous_radius}_{name}"]):
                        raise ValueError("Neighbor count shrank as the radius increased")
            results[f"{radius}_prediction"] = (linear + anomaly[score]).astype(linear.dtype)
            results[f"{radius}_seen"] = seen[score]
            results[f"{radius}_usable"] = usable[score]
            previous_radius = radius
            print(f"{2 * radius + 1}×{2 * radius + 1} inference complete", flush=True)
    return results


def report(output, results):
    truth = results["truth"]
    pixels = results["score_index"][:, 1]
    errors = {r: np.abs(results[f"{r}_prediction"].astype(float) - truth) for r in RADII}
    linear = np.abs(results["linear"].astype(float) - truth)
    lines = [
        "# 2018 年 FY-3C 距平搜索半径试验", "",
        f"固定 A2a 的目标窗口、供体窗口及 {len(truth):,} 个中心评分点。"
        "用 2018 年原始日文件重建 21×21 邻域，沿用同一供体在各偏移位置的原始自然缺失掩膜。"
        "从同一个遮挡后窗口裁取 5×5、11×11 和 21×21。中心锚点和回退规则沿用 A2b，"
        "所有合格邻居距平等权平均。重建后的 5×5 原始值、距平、支持数及评分索引与 A2b 逐点一致。",
        "",
        f"线性插值 MAE 为 {linear.mean():.5f} cm³/cm³。配对差按目标像元聚类自助抽样 {DRAWS:,} 次。"
        "表中的差值为扩大半径后的 MAE 减去 5×5 MAE，负值表示误差下降。",
        "",
        "## 试验一｜总体支持率与误差", "",
        "| 窗口 | 同日可见邻居支持率 | 合格距平支持率 | MAE | 相对 5×5 的配对差［95% 区间］ |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in RADII:
        difference = errors[r] - errors[2]
        lo, hi = cluster_interval(difference, pixels)
        lines.append(
            f"| {2*r+1}×{2*r+1} | {(results[f'{r}_seen'] > 0).mean():.2%} | "
            f"{(results[f'{r}_usable'] > 0).mean():.2%} | {errors[r].mean():.5f} | "
            f"{difference.mean():+.5f} [{lo:+.5f}, {hi:+.5f}] |"
        )
    lines += [
        "", "## 试验二｜按邻居支持变化配对比较", "",
        "合格邻居需在评分当天可见，并在中心可见日期中至少有两个有效锚点。"
        "原本完全没有同日邻居、扩大后获得合格邻居的子集也单独列出。"
        "这些子集按同一批目标评分点进行配对。",
        "",
        "| 窗口 | 分组 | 点数 | 占全部 | 5×5 MAE | 扩大后 MAE | 配对差［95% 区间］ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    original = results["2_usable"] > 0
    for r in RADII[1:]:
        supported = results[f"{r}_usable"] > 0
        for label, use in (
            ("新增合格距平支持", ~original & supported),
            ("原无任何同日邻居且新增合格支持", (results["2_seen"] == 0) & supported),
            ("5×5 已有合格距平支持", original),
            ("扩大后仍无合格距平支持", ~supported),
        ):
            if not use.any():
                continue
            difference = errors[r][use] - errors[2][use]
            lo, hi = cluster_interval(difference, pixels[use])
            lines.append(
                f"| {2*r+1}×{2*r+1} | {label} | {use.sum():,} | {use.mean():.2%} | "
                f"{errors[2][use].mean():.5f} | {errors[r][use].mean():.5f} | "
                f"{difference.mean():+.5f} [{lo:+.5f}, {hi:+.5f}] |"
            )
    lines += ["", "结果基于 2018 年固定移植场景。该场景要求中心遮挡后仍保留至少 5 个观测，"
              "统计区间反映这批样本内配对误差的波动。"
              "逐点预测、邻居数与评分索引见 [半径对比缓存](../details/anomaly_radius_2018.npz)。"]
    save_report(output, "距平搜索半径试验", lines)
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    results = evaluate(args.output, args.data_root)
    np.savez_compressed(args.output / "details/anomaly_radius_2018.npz", **results)
    report(args.output, results)


if __name__ == "__main__":
    main()
