"""Evaluate the fixed FY-3C validation scenes for stages A3a through A5."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_fy3c_anomaly_baseline import TRANSPLANT
from fy3c_benchmark_protocol import CENTER, OUTPUT, PATCHES, SCENES, masked, metrics
from prepare_fy3c_benchmark_diagnostics import discover_files, read_day


NAMES = (*SCENES, TRANSPLANT)
MODELS = {"t1": "T1", "helix": "HELIX", "imputeformer": "ImputeFormer", "cnn": "CNN＋ModernTCN"}
SEED = 20261204
DRAWS = 2000


def save_report(output, name, lines):
    content = "\n".join(lines) + "\n"
    (output / "core_results" / f"{name}.md").write_text(content, encoding="utf-8")


def mae(prediction, truth):
    return float(np.mean(np.abs(prediction.astype(float) - truth)))


def load_scenes(output):
    details = output / "details"
    scenes = {}
    with (np.load(PATCHES, allow_pickle=False) as patches,
          np.load(details / "fixed_protocol_2018.npz", allow_pickle=False) as fixed,
          np.load(details / "mask_transplant_2018.npz", allow_pickle=False) as transplant,
          np.load(details / "anomaly_baseline_2018.npz", allow_pickle=False) as baseline):
        windows = patches["patch_2018"]
        coords = fixed["coords"]
        for scene in NAMES:
            if scene == TRANSPLANT:
                rows, remove, index = (transplant[key] for key in ("target_rows", "remove", "score_index"))
            else:
                rows, remove, index = fixed["validation_rows"], fixed[scene + "_remove"], fixed[scene + "_score_index"]
            truth = windows[rows]
            visible, score = masked(truth, remove)
            np.testing.assert_array_equal(index, baseline[f"{scene}_score_index"])
            np.testing.assert_array_equal(index[:, 0], rows[np.nonzero(score)[0]])
            np.testing.assert_array_equal(truth[:, :, CENTER][score], baseline[f"{scene}_truth"])
            count = baseline[f"{scene}_visible_neighbor_count"]
            np.testing.assert_array_equal(np.isfinite(visible[score]).sum(axis=1), count)
            scenes[scene] = (visible, score, truth[:, :, CENTER][score], count, index)
    return scenes, coords


def shuffle_order(score, index, coords, rng):
    # All loaded windows have a target. Shuffle whole, disjoint neighbor windows.
    sample = np.nonzero(score)[0]
    if len(np.unique(sample)) != len(score):
        raise ValueError("Needs one scored center ID per window")
    starts = np.r_[0, np.flatnonzero(np.diff(sample)) + 1]
    centers = coords[index[starts, 1]].astype(int)
    for _ in range(1000):
        order = rng.permutation(len(centers))
        if np.all(np.abs(centers - centers[order]).max(axis=1) > 4):
            return order
    raise ValueError("Could not permute spatially disjoint donor windows")


def inference(output, stage, batch):
    import torch
    from fy3c_benchmark_models import CenterPrediction
    from run_fy3c_cnn_moderntcn import tensor_input
    from run_fy3c_spatiotemporal_pilot import InMemoryThermalGuard

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required for the checkpoint comparison")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    details = output / "details"
    selected = json.loads((details / "selection_2018.json").read_text(encoding="utf-8"))["selected"]
    scenes, coords = load_scenes(output)
    guard = InMemoryThermalGuard()
    predictions = {}

    @torch.inference_mode()
    def run(model, visible, score, center_mean, std, bf16=False):
        chunks = []
        for start in range(0, len(visible), batch):
            guard()
            values, mask = tensor_input(visible[start:start + batch], center_mean, std, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                normalized = model(values, mask)
            chunks.append(normalized.float().cpu().numpy() * std + center_mean)
        result = np.concatenate(chunks)[score]
        if not np.isfinite(result).all():
            raise ValueError("Non-finite predictions")
        return result

    rng = np.random.default_rng(SEED)
    lines = []
    prepared = {}
    for scene, (visible, score, _, _, index) in scenes.items():
        predictions[f"{scene}_score_index"] = index
        if stage == "a3b":
            # Some windows have no score in a fixed scene. They never enter inference.
            scored = score.any(axis=1)
            visible, score = visible[scored], score[scored]
            order = shuffle_order(score, index, coords, rng)
            predictions[f"{scene}_shuffle_order"] = order
            blank = np.full_like(visible, np.nan)
            shuffled = visible[order].copy()
            for changed in (blank, shuffled):
                changed[:, :, CENTER] = visible[:, :, CENTER]
            prepared[scene] = (blank, shuffled, score)
    previous = np.load(details / "checkpoint_fp32_2018.npz", allow_pickle=False) if stage == "a3b" else None
    for key, label in MODELS.items():
        chosen = selected[key]["winner"]
        checkpoint = torch.load(Path(chosen["checkpoint"]), map_location="cpu", weights_only=True)
        settings = checkpoint["configuration"]
        if settings != chosen["configuration"] or checkpoint["epoch"] != chosen["best_epoch"]:
            raise ValueError(f"Checkpoint metadata mismatch for {label}")
        model = CenterPrediction(key, settings["capacity"])
        model.load_state_dict(checkpoint["state_dict"])
        model.cuda().eval()
        weights = (checkpoint["mean"], checkpoint["std"])
        for scene, (visible, score, truth, count, index) in scenes.items():
            prefix = f"{key}_{scene}"
            if stage == "a3a":
                fp32 = run(model, visible, score, *weights)
                bf16 = run(model, visible, score, *weights, bf16=True)
                predictions[prefix] = fp32
                f, b = mae(fp32, truth), mae(bf16, truth)
                prior = chosen["scenes"].get(scene, {}).get("mae")
                if prior is not None and abs(b - prior) > 0.0001:
                    raise ValueError(f"BF16 did not reproduce the selected run for {prefix}")
                delta = np.abs(fp32 - bf16)
                lines.append(f"| {label} | {scene} | {f:.6f} | {b:.6f} | {b-f:+.6f} | "
                             f"{np.mean(delta):.6f} | {np.max(delta):.6f} |")
            else:
                np.testing.assert_array_equal(index, previous[f"{scene}_score_index"])
                normal = previous[prefix]
                blank, shuffled, altered_score = prepared[scene]
                removed = run(model, blank, altered_score, *weights)
                replaced = run(model, shuffled, altered_score, *weights)
                predictions[f"{prefix}_removed"] = removed
                predictions[f"{prefix}_shuffled"] = replaced
                for group, use in (("全部", np.ones(len(count), bool)), ("原有同日邻居", count > 0)):
                    if use.any():
                        f, b, s = (mae(p[use], truth[use]) for p in (normal, removed, replaced))
                        lines.append(f"| {label} | {scene} | {group} | {use.sum():,} | {f:.5f} | "
                                     f"{b:.5f} | {s:.5f} | {b-f:+.5f} | {s-f:+.5f} |")
        del model, checkpoint
        torch.cuda.empty_cache()
        print(f"{stage.upper()} {label} complete", flush=True)
    if previous is not None:
        previous.close()
    if stage == "a3a":
        np.savez_compressed(details / "checkpoint_fp32_2018.npz", **predictions)
        header = ["# A3a｜FP32 与 BF16 推理核查", "",
                  f"同一 GPU 上串行推理，批量 {batch}。关闭 TF32。BF16 使用自动混合精度，"
                  "预测均转为 FP32 后还原到物理单位。八个场景用相同检查点和评分点。",
                  "",
                  "| 模型 | 场景 | FP32 MAE | BF16 MAE | BF16−FP32 MAE | 平均绝对预测差 | 最大绝对预测差 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        save_report(output, "A3a_推理精度核查", header + lines)
    else:
        np.savez_compressed(details / "checkpoint_ablation_2018.npz", **predictions)
        header = ["# A3b｜邻居消融", "",
                  f"固定中心输入和评分点，使用 FP32，比较原输入、邻居全置缺失、"
                  f"同场景邻居窗口整组随机置换。置换种子 {SEED}，供体与目标的 5×5 网格范围无重叠。"
                  "置换一起移动供体的数值与缺失格局。结果描述检查点对输入干预的敏感性。",
                  "",
                  "| 模型 | 场景 | 分组 | 评分点 | 原输入 MAE | 置缺 MAE | 置换 MAE | 置缺增量 | 置换增量 |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        save_report(output, "A3b_邻居消融", header + lines)


def natural_support(coords, data_root):
    files = discover_files(data_root, {2018})
    if not files:
        raise ValueError("No 2018 FY-3C source files")
    offset = np.indices((5, 5)).reshape(2, -1).T - 2
    neighbors = coords[:, None] + np.delete(offset, CENTER, axis=0)
    rr, cc = neighbors.transpose(2, 0, 1)
    missing_total, supported_total = 0, 0
    for path in files.values():
        combined = read_day(path)[0][2]
        valid = np.isfinite(combined)
        inside = (rr >= 0) & (rr < valid.shape[0]) & (cc >= 0) & (cc < valid.shape[1])
        covered = inside & valid[rr.clip(0, valid.shape[0] - 1), cc.clip(0, valid.shape[1] - 1)]
        missing = ~valid[tuple(coords.T)]
        missing_total += np.count_nonzero(missing)
        supported_total += np.count_nonzero(missing & covered.any(axis=1))
    return supported_total, missing_total, len(files)


def cluster_interval(difference, pixels, supported=None, weight=None):
    unique, group = np.unique(pixels, return_inverse=True)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(len(unique), size=(DRAWS, len(unique)))

    def average(use):
        n = np.bincount(group[use], minlength=len(unique))[indices].sum(axis=1)
        totals = np.bincount(group[use], weights=difference[use], minlength=len(unique))[indices].sum(axis=1)
        return np.divide(totals, n, out=np.full(DRAWS, np.nan), where=n > 0)

    distribution = (average(np.ones(len(group), dtype=bool)) if supported is None else
                    weight * average(supported) + (1 - weight) * average(~supported))
    return np.nanpercentile(distribution, [2.5, 97.5]) if len(unique) >= 2 else [np.nan, np.nan]


def baseline_arrays(saved, scene):
    linear = saved[f"{scene}_linear"]
    corrected = (linear + saved[f"{scene}_mean_anomaly"]).astype(linear.dtype)
    return linear, corrected


def a4(output, data_root):
    details = output / "details"
    with (np.load(details / "anomaly_baseline_2018.npz", allow_pickle=False) as saved,
          np.load(details / "checkpoint_fp32_2018.npz", allow_pickle=False) as predictions,
          np.load(details / "ridge_baseline_2018.npz", allow_pickle=False) as ridge,
          np.load(details / "fixed_protocol_2018.npz", allow_pickle=False) as fixed):
        target = np.unique(saved[f"{TRANSPLANT}_score_index"][:, 1])
        hits, total, days = natural_support(fixed["coords"][target], data_root)
        weight = hits / total
        lines = [
            "# A4｜按邻居支持分组的配对比较", "",
            f"用移植场景的 {len(target):,} 个目标像元和 2018 年有原始日文件的 {days} 天重算自然缺口。"
            f"同日 5×5 支持率为 **{hits:,}/{total:,}（{weight:.2%}）**。全年比例按缺口像元日汇总，"
            "未将缺原始文件的日期计入。加权误差从模拟移植场景的有邻居和无邻居两组估计。", "",
            f"差值为方法 MAE 减参照 MAE，负值表示方法误差较低。"
            f"按目标像元配对聚类自助法抽样 {DRAWS:,} 次，报告逐项 95% 区间。"
            "加权区间固定实测支持率，未计入权重估计的不确定性。单位为 cm³/cm³。", "",
            "| 场景 | 可见邻居数 | 点数 | 方法 | MAE | 相对线性差 [95% 区间] | 相对距平差 [95% 区间] |",
            "|---|---|---:|---|---:|---:|---:|",
        ]
        for scene in NAMES:
            index = saved[f"{scene}_score_index"]
            np.testing.assert_array_equal(index, predictions[f"{scene}_score_index"])
            np.testing.assert_array_equal(index, ridge[f"{scene}_score_index"])
            truth, counts = (saved[f"{scene}_{key}"] for key in ("truth", "visible_neighbor_count"))
            linear, anomaly = baseline_arrays(saved, scene)
            methods = {"线性插值": linear, "插值＋距平": anomaly, "岭回归": ridge[f"{scene}_prediction"]}
            methods.update({label: predictions[f"{key}_{scene}"] for key, label in MODELS.items()})
            selections = [("全部", counts >= 0), ("0", counts == 0), ("1–5", (counts >= 1) & (counts <= 5)),
                          ("6–23", (counts >= 6) & (counts <= 23)), ("24", counts == 24)]
            if scene == TRANSPLANT:
                selections.append(("自然支持率加权", counts >= 0))
            for group, use in selections:
                if not use.any():
                    continue
                supported = counts[use] > 0 if group == "自然支持率加权" else None

                def estimate(values):
                    if supported is None:
                        return values.mean()
                    return weight * values[supported].mean() + (1 - weight) * values[~supported].mean()

                errors = {name: np.abs(pred[use].astype(float) - truth[use]) for name, pred in methods.items()}
                for name, error in errors.items():
                    differences = []
                    for reference in ("线性插值", "插值＋距平"):
                        d = error - errors[reference]
                        lo, hi = cluster_interval(d, index[use, 1], supported, weight)
                        interval = f"[{lo:+.5f}, {hi:+.5f}]" if np.isfinite(lo) else "区间缺样"
                        differences.append(f"{estimate(d):+.5f} {interval}")
                    lines.append(f"| {scene} | {group} | {use.sum():,} | {name} | {estimate(error):.5f} | "
                                 f"{differences[0]} | {differences[1]} |")
    save_report(output, "A4_分组与支持率加权", lines)
    print(f"A4 natural support: {hits}/{total} ({weight:.4%})", flush=True)


def a5(output):
    details = output / "details"
    lines = ["# A5｜同日邻居为零时回退至线性插值", "",
             "评分当天可见邻居数为 0 时用线性插值，其余保留现有检查点预测。"
             "整窗遮挡场景全部触发回退，与线性插值逐点一致。这里比较部署规则，"
             "整窗场景的回退结果不计为模型提升。", "",
             "| 模型 | 场景 | 触发比例 | 原 MAE | 回退后 MAE | 线性插值 MAE | MAE 变化 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    with (np.load(details / "anomaly_baseline_2018.npz", allow_pickle=False) as saved,
          np.load(details / "checkpoint_fp32_2018.npz", allow_pickle=False) as predictions):
        for scene in NAMES:
            np.testing.assert_array_equal(saved[f"{scene}_score_index"], predictions[f"{scene}_score_index"])
            truth, count = (saved[f"{scene}_{key}"] for key in ("truth", "visible_neighbor_count"))
            linear = saved[f"{scene}_linear"]
            fallback = count == 0
            use = np.ones(len(truth), dtype=bool)
            linear_mae = mae(linear, truth)
            for key, label in MODELS.items():
                prediction = predictions[f"{key}_{scene}"]
                gated = np.where(fallback, linear, prediction)
                if scene.startswith("patch_"):
                    np.testing.assert_array_equal(gated, linear)
                before, after = mae(prediction, truth), mae(gated, truth)
                metrics(gated, truth, use)
                lines.append(f"| {label} | {scene} | {fallback.mean():.2%} | {before:.5f} | "
                             f"{after:.5f} | {linear_mae:.5f} | {after-before:+.5f} |")
    save_report(output, "A5_插值回退验证", lines)
    print("A5 verified all three patch scenes against exact linear predictions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("a3a", "a3b", "a4", "a5"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--data-root", type=Path, default=OUTPUT.parents[3] / "data")
    args = parser.parse_args()
    if args.stage in ("a3a", "a3b"):
        inference(args.output, args.stage, args.batch)
    elif args.stage == "a4":
        a4(args.output, args.data_root)
    else:
        a5(args.output)


if __name__ == "__main__":
    main()
