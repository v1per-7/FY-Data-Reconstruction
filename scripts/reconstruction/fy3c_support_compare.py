"""Compare training recipes on the same FY labels, including the original protocol."""

import csv
import json

import numpy as np
from fy3c.io import csvout
from fy3c.metrics import interval
from fy3c.support_data import D
from fy3c_support_report import grey, ink, orange, plt, teal, writefig


def graph():
    with (D / "held_metrics.csv").open(encoding="utf-8-sig") as f:
        rows = {
            row["group"]: {k: float(v) for k, v in row.items() if k != "group"}
            for row in csv.DictReader(f)
        }
    fig = plt.figure(figsize=(12, 6.2))
    fig.text(0.045, 0.916, "长缺失训练能改善哪些场景？", fontsize=18, weight="bold")
    fig.text(
        0.045,
        0.855,
        "2019 年空间留出区    /    30、45、60 天人工连续遮挡    /    三个种子先平均预测，再计算 MAE",
        color=grey,
    )
    a = fig.add_axes([0.125, 0.228, 0.373, 0.476])
    b = fig.add_axes([0.606, 0.228, 0.345, 0.476])
    a.set_title("A    相同评分点上的误差", loc="left", pad=17, fontsize=12, weight="bold")
    b.set_title("B    改用新样本后，误差改变多少？", loc="left", pad=17, fontsize=12, weight="bold")
    groups = ["long", "center", "local", "patch", "supported", "sparse", "empty"]
    labels = ["全部", "仅遮中心", "遮挡 3×3", "遮挡 5×5", "≥5 天", "1–4 天", "0 天"]
    y = np.array([0, 1.5, 2.5, 3.5, 5, 6, 7])
    for ax in [a, b]:
        ax.set_ylim(7.65, -0.65)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e5ebee")
        for pos in [0.75, 4.25]:
            ax.axhline(pos, color="#c9d8e0", lw=1)
    for offset, key, label, c, m in [
        (-0.2, "same", "同日距平", "#875e9d", "D"),
        (0, "control", "旧样本训练", orange, "s"),
        (0.2, "mix", "新样本训练", teal, "o"),
    ]:
        a.scatter(
            [1000 * rows[g][key] for g in groups], y + offset, label=label, s=35, marker=m, color=c
        )
    a.set_yticks(y, labels)
    a.set_xlim(left=0)
    a.set_xlabel("MAE × 1,000，越小越好", labelpad=9)
    a.legend(
        ncol=3,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.54, 1.14),
        fontsize=9,
        handletextpad=0.25,
    )
    b.set_yticks(y, [f"{int(rows[k]['n']):,} 点" for k in groups], fontsize=9)
    b.axvline(0, color=ink, lw=1)
    for j, k in enumerate(groups):
        r = rows[k]
        delta, lo, hi = [r["control_" + tag] * 1000 for tag in ["delta", "lo", "hi"]]
        c = teal if hi < 0 else orange if lo > 0 else grey
        b.plot([lo, hi], [y[j]] * 2, c=c, lw=1.8)
        b.scatter(delta, y[j], c=c, s=40, zorder=3)
    b.set_xlabel("新减旧的 MAE × 1,000，负值为改善", labelpad=9)
    fig.text(
        0.047,
        0.079,
        "下三行按遮挡后 31 天内中心观测天数分组。两组模型均使用 91 天 ImputeFormer，31 天无值时统一以长窗口线性估计作初值。",
        fontsize=9.3,
        color=grey,
    )
    fig.text(
        0.047,
        0.037,
        "右图横线为空间块配对重采样 95% 区间。仅计入 91 天内中心至少有一次观测的窗口，误差单位 cm³/cm³。",
        fontsize=9.3,
        color=grey,
    )
    writefig(fig, "02_新旧样本对照")
    with (
        np.load(D / "2019_data.npz") as h,
        np.load(D / "held_predictions.npz") as p,
        np.load(D / "frozen_held.npz") as f,
    ):
        i, t = np.where(h["score"])
        m = h["meta"][i]
        block = m[:, 0] // 30 * 50 + m[:, 1] // 30
        y = h["truth"][i, t]
        large = h["length"][i] >= 30
        a = h["n31"][i]
        b = h["n91"][i]
        near = p["qual"][i, t]
        daily = (h["x"][i, t + 30] >= 0).any(-1).sum(1)
        cnn = f["CNN"][i, t]
        sets = dict(
            all=large,
            original=large & (a >= 5),
            limited=large & (a < 5),
            empty=large & (a == 0),
            no_center=b == 0,
            no_center_neighbor=(b == 0) & (daily > 0),
            no_center_today_empty=(b == 0) & (daily == 0),
        )
        for key, q in zip(
            ["0", "1-3", "4-8", "9+"],
            [near == 0, (near > 0) & (near < 4), (near >= 4) & (near < 9), near >= 9],
        ):
            sets["neighbor_" + key] = large & q
        records = []
        for tag, ids in sets.items():
            for key, pred in [
                ("CNN", cnn),
                ("IF_frozen", f["IF91"][i, t]),
                ("linear", p["linear"][i, t]),
                ("same", p["same"][i, t]),
                ("control", p["control"][i, t]),
                ("mix", p["mix"][i, t]),
            ]:
                out = p["mix"][i, t]
                q = ids & np.isfinite(pred)
                common = q & np.isfinite(out)
                if not q.any():
                    continue
                row = dict(
                    group=tag,
                    method=key,
                    total=ids.sum(),
                    available=q.sum(),
                    mae=abs(pred[q] - y[q]).mean(),
                    common=common.sum(),
                )
                if common.any():
                    e = abs(out[common] - y[common])
                    ref = abs(pred[common] - y[common])
                    row.update(paired_mix=e.mean(), paired_ref=ref.mean(), delta=(e - ref).mean())
                    row["lo"], row["hi"] = interval(e - ref, block[common])
                records.append(row)
        csvout(D / "additional_pairs.csv", records)
        assert np.allclose(p["linear"], f["linear91"], equal_nan=True)
        assert np.allclose(p["same"], f["same91"], equal_nan=True)
        for tag in ["mix", "control"]:
            assert np.allclose(
                p[tag],
                np.mean([p[tag + "_" + str(seed)] for seed in range(20261026, 20261029)], 0),
                equal_nan=True,
            )
            for seed in range(20261026, 20261029):
                run = f"{tag}_{seed}"
                cfg = json.loads((D / (run + ".json")).read_text())
                curve = json.loads((D / (run + "_curve.json")).read_text())
                assert min(v["dev"] for v in curve) == cfg["best"]
                assert curve[cfg["best_epoch"] - 1]["dev"] == cfg["best"]


if __name__ == "__main__":
    graph()
