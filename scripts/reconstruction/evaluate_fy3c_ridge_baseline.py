"""Fit the A2c ridge baseline and score the eight fixed FY-3C scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_fy3c_anomaly_baseline import TRANSPLANT, anomaly_baseline
from fy3c_benchmark_protocol import (
    CENTER, OUTPUT, PATCHES, REFERENCE, SCENES, YEARS, evaluation_remove, masked, metrics,
)
from prepare_fy3c_benchmark_diagnostics import transplant_masks


SEED = 20261203
NAMES = (*SCENES, TRANSPLANT)
FEATURES = ("linear", "mean_anomaly", "visible_neighbor_count", "gap_days")
PENALTIES = (0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0)


def gap_lengths(visible):
    missing = ~np.isfinite(visible[:, :, CENTER])
    lengths = np.zeros(missing.shape, dtype=np.uint8)
    for i, row in enumerate(missing):
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        for start, end in edges.reshape(-1, 2):
            lengths[i, start:end] = end - start
    return lengths


def training_scenes(windows, rows, pixels, starts, year):
    rng = np.random.default_rng(SEED + year)
    truth = windows[rows]
    random_mask = np.zeros(truth.shape[:2], dtype=bool)
    for i, center in enumerate(truth[:, :, CENTER]):
        observed = np.flatnonzero(np.isfinite(center))
        n = min(len(observed) - 1, max(1, round(0.2 * len(observed))))
        random_mask[i, rng.choice(observed, n, replace=False)] = True
    vertical = rng.integers(2, size=len(rows))
    for scene in SCENES:
        yield scene, truth, evaluation_remove(truth, random_mask, scene, vertical)
    target, _, remove, _ = transplant_masks(windows, rows, pixels, starts)
    yield TRANSPLANT, windows[target], remove


def training_examples(folds, train_years, center_mean):
    for year in train_years:
        for x, no_anchor, y in folds[year].values():
            features = x.copy()
            features[no_anchor, 0] = center_mean
            yield features, y


def pool_examples(examples):
    features, targets = zip(*examples)
    return np.concatenate(features), np.concatenate(targets)


def fit_ridge(features, targets, penalty):
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1
    normalized = (features - mean) / scale
    intercept = float(targets.mean())
    # Solve mean squared error + penalty times squared standardized coefficients.
    gram = normalized.T @ normalized / len(targets)
    rhs = normalized.T @ (targets - intercept) / len(targets)
    coefficients = np.linalg.lstsq(gram + penalty * np.eye(len(FEATURES)), rhs, rcond=None)[0]
    return mean, scale, intercept, coefficients


def predict(features, model):
    mean, scale, intercept, coefficients = model
    return intercept + ((features - mean) / scale) @ coefficients


def fit_training_years(output):
    with (np.load(output / "details/fixed_protocol_2018.npz", allow_pickle=False) as fixed,
          np.load(REFERENCE, allow_pickle=False) as ref,
          np.load(PATCHES, allow_pickle=False) as patches):
        train_ids = fixed["train_ids"]
        np.testing.assert_array_equal(ref["coords"], fixed["coords"])
        date_years = ref["dates"].astype("datetime64[Y]").astype(int) + 1970
        daily = ref["series"][np.isin(date_years, YEARS)][:, train_ids]
        daily_years = date_years[np.isin(date_years, YEARS)]
        folds = {}
        for year in YEARS:
            windows = patches[f"patch_{year}"]
            pixels, starts = ref[f"pixels_{year}"], ref[f"starts_{year}"]
            rows = np.flatnonzero(np.isin(pixels, train_ids))
            if not np.all(date_years[starts[rows]] == year):
                raise ValueError(f"Incorrect training year in {year} windows")
            np.testing.assert_allclose(
                windows[rows, :, CENTER], ref[f"core_{year}"][rows, :, 0],
                atol=1e-6, rtol=0, equal_nan=True,
            )
            scenes = {}
            for name, truth, remove in training_scenes(windows, rows, pixels, starts, year):
                visible, score = masked(truth, remove)
                linear, anomaly, seen, _ = anomaly_baseline(visible, 0.0)
                x = np.column_stack((linear[score], anomaly[score], seen[score], gap_lengths(visible)[score]))
                no_anchor = ~np.isfinite(visible[:, :, CENTER]).any(axis=1)
                sample, _ = np.where(score)
                scenes[name] = (x, no_anchor[sample], truth[:, :, CENTER][score].astype(float))
            folds[year] = scenes
    results = {str(penalty): {} for penalty in PENALTIES}
    for year in YEARS:
        fit_years = [other for other in YEARS if other != year]
        fallback = float(np.nanmean(daily[daily_years != year]))
        x, y = pool_examples(training_examples(folds, fit_years, fallback))
        validation = list(training_examples(folds, [year], fallback))
        for penalty in PENALTIES:
            model = fit_ridge(x, y, penalty)
            results[str(penalty)][str(year)] = float(np.mean([
                np.abs(predict(xx, model) - yy).mean() for xx, yy in validation
            ]))
    cv_mae = {key: float(np.mean(list(scores.values()))) for key, scores in results.items()}
    selected = min(cv_mae, key=cv_mae.get)
    mean = float(np.nanmean(daily))
    x, y = pool_examples(training_examples(folds, YEARS, mean))
    model = fit_ridge(x, y, float(selected))
    loc, scale, intercept, coefficients = model
    config = dict(
        training_years=YEARS, features=FEATURES, training_records=len(y), seed=SEED,
        penalty=float(selected), cv_equal_weight_mae=cv_mae, cv_mae_by_year=results,
        feature_mean=loc.tolist(), feature_scale=scale.tolist(), intercept=intercept,
        standardized_coefficients=coefficients.tolist(), linear_fallback=mean,
    )
    return model, config


def score_2018(output, model):
    details = output / "details"
    previous = json.loads((details / "anomaly_baseline_metrics_2018.json").read_text(encoding="utf-8"))
    summary, predictions = {}, {}
    with (np.load(PATCHES, allow_pickle=False) as patches,
          np.load(details / "fixed_protocol_2018.npz", allow_pickle=False) as fixed,
          np.load(details / "mask_transplant_2018.npz", allow_pickle=False) as transplant,
          np.load(details / "anomaly_baseline_2018.npz", allow_pickle=False) as saved):
        windows = patches["patch_2018"]
        for name in NAMES:
            if name == TRANSPLANT:
                rows, remove, index = (transplant[key] for key in ("target_rows", "remove", "score_index"))
            else:
                rows, remove, index = fixed["validation_rows"], fixed[name + "_remove"], fixed[name + "_score_index"]
            truth = windows[rows]
            visible, score = masked(truth, remove)
            np.testing.assert_array_equal(index, saved[f"{name}_score_index"])
            np.testing.assert_allclose(truth[:, :, CENTER][score], saved[f"{name}_truth"], atol=1e-6, rtol=0)
            x = np.column_stack([saved[f"{name}_{feature}"] for feature in FEATURES[:-1]]
                                + [gap_lengths(visible)[score]])
            prediction = predict(x, model)
            labels = saved[f"{name}_truth"]
            ridge = metrics(prediction, labels, np.ones(len(labels), dtype=bool))
            summary[name] = {**previous[name], "ridge": ridge}
            predictions[f"{name}_prediction"] = prediction
            predictions[f"{name}_score_index"] = index
    np.savez_compressed(details / "ridge_baseline_2018.npz", **predictions)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    model, config = fit_training_years(args.output)
    details = args.output / "details"
    (details / "ridge_baseline_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    summary = score_2018(args.output, model)
    (details / "ridge_baseline_metrics_2018.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# A2c｜2018 年岭回归基线",
        "",
        "以中心线性插值值、合格邻居平均距平、同日可见邻居数和遮挡后实际连续缺口长度预测中心 VSM。"
        "无合格距平时距平特征取零。回归对全部评分点输出预测，保留 VSM 原始单位且未截断。",
        "",
        f"仅用 2014–2017 年训练侧数据生成八类模拟遮挡并拟合。"
        f"正则强度按逐年留一、八场景等权 MAE 选择。最终拟合使用 {config['training_records']:,} 条评分样本，"
        f"选中正则系数 {config['penalty']:g}。2018 年只用于固定场景评分。",
        "",
        "| 场景 | 评分点 | 线性插值 MAE | 插值＋距平 MAE | 岭回归 MAE | 岭回归相对距平降幅 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = ("中心随机 20%", "中心缺 7 天", "中心缺 14 天", "整窗缺 1 天",
              "整窗缺 7 天", "整窗缺 14 天", "条带缺 7 天", "真实掩膜移植")
    for label, values in zip(labels, summary.values()):
        linear, anomaly, ridge = (values[key] for key in ("linear", "linear_plus_anomaly", "ridge"))
        reduction = 1 - ridge["mae"] / anomaly["mae"]
        lines.append(f"| {label} | {ridge['n']:,} | {linear['mae']:.5f} | {anomaly['mae']:.5f} | "
                     f"{ridge['mae']:.5f} | {reduction:+.2%} |")
    lines += ["", "MAE 单位为 cm³/cm³，降幅为正表示岭回归误差低于距平基线。"
              "配置及逐年验证分数见 [拟合配置](../details/ridge_baseline_config.json)，"
              "逐点评分索引和预测见 [评分缓存](../details/ridge_baseline_2018.npz)。"]
    content = "\n".join(lines) + "\n"
    (args.output / "core_results/A2c_岭回归基线.md").write_text(content, encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
