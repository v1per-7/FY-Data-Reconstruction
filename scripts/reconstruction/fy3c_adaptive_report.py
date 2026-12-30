"""Stage 3 concise figure for the held-year assessment."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fy3c.adaptive import DETAIL as D
from fy3c.adaptive import OUT


def chart():
    with (D / "held_scores.csv").open(encoding="utf-8-sig") as f:
        rows = {
            r["group"]: {k: float(v) for k, v in r.items() if k != "group"}
            for r in csv.DictReader(f)
        }
    ink = "#14324a"
    teal = "#007b73"
    grey = "#455f76"
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "font.size": 10.5,
            "text.color": ink,
            "axes.labelcolor": grey,
            "xtick.color": grey,
            "ytick.color": grey,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fig = plt.figure(figsize=(12, 5.8))
    fig.text(0.04, 0.90, "长缺口重建有改善，动态选窗的额外收益很小", fontsize=18, weight="bold")
    fig.text(
        0.04,
        0.822,
        "FY-3C   /   2019 年空间留出区   /   30、45、60 天人工遮挡   /   28,258 个共同评分点，60 个空间块",
        color=grey,
    )
    a = fig.add_axes([0.16, 0.26, 0.315, 0.43])
    b = fig.add_axes([0.615, 0.26, 0.33, 0.43])
    a.set_title("A    平均绝对误差，越低越好", pad=18, loc="left", weight="bold", fontsize=12)
    keys = ["linear", "mix", "same", "rule", "fixed", "learn"]
    values = np.array([rows["long"][k] for k in keys])
    y = np.array([0, 1, 2, 3.5, 4.5, 5.5])
    colors = ["#a1b3c2", "#8097af", "#b55828", "#5ca9a2", teal, "#368b9f"]
    a.barh(y, values, height=0.67, color=colors)
    a.set_yticks(
        y, ["线性插值", "上轮长缺失训练", "同日邻居距平", "规则选窗", "固定 91 天", "学习融合"]
    )
    for i, v in enumerate(values):
        a.text(v + 0.0006, y[i], f"{v:.5f}", va="center", fontsize=9.6)
    a.invert_yaxis()
    a.set_xlim(0, 0.039)
    a.set_xticks([0, 0.01, 0.02, 0.03])
    a.set_xlabel("MAE（cm³/cm³）", labelpad=8)
    b.set_title("B    学习融合分给各窗口的平均权重", pad=18, loc="left", weight="bold", fontsize=12)
    labels = ["days30", "days45", "days60", "patch"]
    y = np.array([0, 1, 2, 3.5])
    left = np.zeros(4)
    for n, c in zip([31, 61, 91], ["#bad9e7", "#4c91b2", "#13546d"]):
        frac = np.array([rows[k][f"learn_weight{n}"] for k in labels])
        b.barh(y, frac, left=left, color=c, height=0.63, label=f"{n} 天")
        for i, v in enumerate(frac):
            if v > 0.07:
                b.text(
                    left[i] + v / 2,
                    y[i],
                    f"{100 * v:.1f}%",
                    va="center",
                    ha="center",
                    color="white",
                    weight="bold",
                )
        left += frac
    b.set_xlim(0, 1)
    b.set_yticks(y, ["30 天", "45 天", "60 天", "整片 5×5"])
    b.set_xticks([])
    b.invert_yaxis()
    b.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    fig.text(
        0.04,
        0.095,
        "学习融合比固定 91 天的 MAE 低 0.000067，空间块配对 95% 区间为 [−0.000163, +0.000025]，包含零。",
        color=grey,
    )
    fig.text(
        0.04,
        0.045,
        "三种新方案共享已冻结的 ImputeFormer 分支和相同的 MLP 结构。无中心观测的尺度权重为零。整片遮挡跨三档时长统计。",
        color=grey,
        fontsize=9.5,
    )
    fig.savefig(OUT / "第三步_窗口与精度.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    chart()
