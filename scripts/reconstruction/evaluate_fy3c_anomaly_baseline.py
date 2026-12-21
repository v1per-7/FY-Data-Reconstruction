"""Evaluate A2b on the eight fixed 2018 FY-3C validation scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fy3c_benchmark_protocol import CENTER, OUTPUT, PATCHES, REFERENCE, SCENES, baselines, masked, metrics


TRANSPLANT = "mask_transplant"


def anomaly_baseline(visible, mean, center=CENTER):
    linear, _, _, visible_count = baselines(visible, mean, center=center)
    residual_sum = np.zeros(linear.shape, dtype=np.float64)
    usable_count = np.zeros(linear.shape, dtype=np.intp)
    for i, window in enumerate(visible):
        center_visible = np.isfinite(window[:, center])
        for channel in range(window.shape[1]):
            if channel == center:
                continue
            values = window[:, channel]
            observed = np.isfinite(values)
            anchors = np.flatnonzero(center_visible & observed)
            if len(anchors) < 2:
                continue
            days = np.flatnonzero(~center_visible & observed)
            background = np.interp(days, anchors, values[anchors])
            residual_sum[i, days] += values[days] - background
            usable_count[i, days] += 1
    anomaly = np.divide(residual_sum, usable_count, out=np.zeros_like(residual_sum), where=usable_count > 0)
    return linear, anomaly, visible_count, usable_count


def evaluate(output):
    details = output / "details"
    mean = json.loads((output / "config.json").read_text(encoding="utf-8"))["mean"]
    previous = json.loads((details / "baselines_2018.json").read_text(encoding="utf-8"))
    with np.load(PATCHES, allow_pickle=False) as patches:
        windows = patches["patch_2018"]
    with np.load(REFERENCE, allow_pickle=False) as reference:
        labels = reference["core_2018"][:, :, 0]
        pixels = reference["pixels_2018"]
        starts = reference["starts_2018"]
    np.testing.assert_allclose(windows[:, :, CENTER], labels, atol=1e-6, rtol=0)
    collected, summary = {}, {}
    with (np.load(details / "fixed_protocol_2018.npz", allow_pickle=False) as fixed,
          np.load(details / "mask_transplant_2018.npz", allow_pickle=False) as transplant):
        rows = fixed["validation_rows"]
        np.testing.assert_array_equal(transplant["validation_rows"], rows)
        for name in (*SCENES, TRANSPLANT):
            if name == TRANSPLANT:
                target, remove, index = (transplant[key] for key in ("target_rows", "remove", "score_index"))
            else:
                target, remove, index = rows, fixed[name + "_remove"], fixed[name + "_score_index"]
            visible, score = masked(windows[target], remove)
            sample, day = np.where(score)
            np.testing.assert_array_equal(
                index, np.column_stack((target[sample], pixels[target[sample]], starts[target[sample]] + day)),
            )
            linear, anomaly, seen, usable = anomaly_baseline(visible, mean)
            corrected = (linear + anomaly).astype(linear.dtype)
            counts = usable[score]
            np.testing.assert_array_equal(corrected[score][counts == 0], linear[score][counts == 0])
            linear_metrics = metrics(linear, labels[target], score)
            if name in previous:
                for metric, expected in previous[name]["linear"].items():
                    np.testing.assert_allclose(linear_metrics[metric], expected, atol=1e-10, rtol=0)
            if name == TRANSPLANT:
                np.testing.assert_array_equal(seen[score], transplant["visible_neighbor_count"])
            summary[name] = {
                "linear": linear_metrics,
                "linear_plus_anomaly": metrics(corrected, labels[target], score),
                "same_day_support_fraction": float((seen[score] > 0).mean()),
                "anomaly_support_fraction": float((counts > 0).mean()),
            }
            for key, values in {
                "score_index": index, "truth": labels[target][score], "linear": linear[score],
                "mean_anomaly": anomaly[score], "visible_neighbor_count": seen[score],
                "usable_neighbor_count": counts,
            }.items():
                collected[f"{name}_{key}"] = values
    np.savez_compressed(details / "anomaly_baseline_2018.npz", **collected)
    return summary


def report(output, summary):
    lines = [
        "# A2b｜2018 年线性插值与邻居距平基线",
        "",
        "沿用原七个场景与 A2a 的固定评分点。中心插值仅使用遮挡后可见的日期。"
        "邻居背景仅使用同一批日期中该邻居有效的观测，至少需要两个锚点。"
        "以当日可见邻居的观测减去各自的背景，并将平均距平加到中心插值。"
        "中心与邻居的端点外均沿用最近锚点。没有合格距平时沿用中心插值，"
        "中心全窗缺测时沿用训练均值。预测保持原始单位，未截断。",
        "",
        "| 场景 | 评分点 | 线性插值 MAE | 插值＋距平 MAE | MAE 降幅 | 同日邻居支持 | 合格距平支持 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = dict(zip((*SCENES, TRANSPLANT), (
        "中心随机 20%", "中心缺 7 天", "中心缺 14 天", "整窗缺 1 天",
        "整窗缺 7 天", "整窗缺 14 天", "条带缺 7 天", "真实掩膜移植",
    )))
    for name, result in summary.items():
        linear, corrected = result["linear"], result["linear_plus_anomaly"]
        reduction = 1 - corrected["mae"] / linear["mae"]
        lines.append(
            f"| {labels[name]} | {linear['n']:,} | {linear['mae']:.5f} | {corrected['mae']:.5f} | "
            f"{reduction:+.2%} | {result['same_day_support_fraction']:.2%} | "
            f"{result['anomaly_support_fraction']:.2%} |"
        )
    lines += [
        "",
        "MAE 单位为 cm³/cm³，降幅为正表示误差下降。合格距平支持率的分母为该场景的所有评分点，"
        "仅有至少一个同日可见且满足锚点要求的邻居时，才计为合格距平支持。",
        "",
        "逐点输入和评分索引见 [anomaly_baseline_2018.npz](../details/anomaly_baseline_2018.npz)。"
        "完整场景指标见 [anomaly_baseline_metrics_2018.json](../details/anomaly_baseline_metrics_2018.json)。",
    ]
    content = "\n".join(lines) + "\n"
    (output / "core_results/A2b_距平基线.md").write_text(content, encoding="utf-8")
    (output / "details/anomaly_baseline_metrics_2018.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    print(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report(args.output, evaluate(args.output))


if __name__ == "__main__":
    main()
