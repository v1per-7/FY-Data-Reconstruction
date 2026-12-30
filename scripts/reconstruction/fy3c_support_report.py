"""Build compact reports and figures using cached point predictions only."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fy3c.io import csvout
from fy3c.metrics import interval
from fy3c.support_data import OUT, D, names
from matplotlib.colors import LinearSegmentedColormap

ink = "#163247"
teal = "#007a78"
orange = "#b84920"
grey = "#526c7d"
plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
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
cmap = LinearSegmentedColormap.from_list("mae", ["#d7f2e9", "#f6f2dc", "#f6b184", "#a93321"])


def writefig(fig, key):
    fig.savefig(OUT / (key + ".png"), dpi=155, facecolor="white")
    plt.close(fig)


def first():
    with np.load(D / "cliff.npz") as h:
        z = dict(h)
    y = z["truth"]
    days = [3, 7, 14, 21, 30, 45, 60]
    method = ["linear91", "same91", "CNN", "CR", "IF91", "T1"]
    labels = [
        "线性插值",
        "同日邻居距平",
        "CNN＋ModernTCN",
        "CNN 残差",
        "ImputeFormer＋MLP",
        "T1 残差",
    ]
    paired = np.logical_and.reduce([np.isfinite(z[k][:5, 5]) for k in method]).all(0)
    x = np.arange(5)
    fig = plt.figure(figsize=(12, 6.1))
    fig.text(0.045, 0.915, "邻居能提供多少信息，旧模型又用到了多少？", fontsize=18, weight="bold")
    fig.text(
        0.045,
        0.85,
        "2018 年可控遮挡    /    5×5 邻域    /    MAE × 1,000，越低越好    /    湿度单位 cm³/cm³",
        color=grey,
    )
    a = fig.add_axes([0.074, 0.227, 0.37, 0.50])
    a.set_title("A    同日邻居距平，固定 91 天窗口", loc="left", pad=14, fontsize=12, weight="bold")
    arr = abs(z["same91"][:, :5] - y).mean(2) * 1000
    a.imshow(arr, aspect="auto", cmap=cmap, vmin=7, vmax=35)
    for i, j in np.ndindex(arr.shape):
        a.text(
            j,
            i,
            f"{arr[i, j]:.1f}",
            ha="center",
            va="center",
            color="white" if arr[i, j] > 26 else ink,
        )
    a.set_xticks(x, [0, 2, 6, 12, 18])
    a.set_yticks(range(7), [f"{d} 天" for d in days])
    a.set_xlabel("目标日保留的可校准邻居数", labelpad=8)
    a.set_ylabel("遮挡时长")
    b = fig.add_axes([0.525, 0.227, 0.43, 0.50])
    b.set_title("B    保留全部原有邻居，仅遮挡中心", loc="left", pad=14, fontsize=12, weight="bold")
    colors = [grey, teal, "#5876c5", "#96589a", orange, "#b78519"]
    rows = []
    for i, (k, label, col) in enumerate(zip(method, labels, colors)):
        pred = z[k][:5, 5, paired]
        mae = abs(pred - y[paired]).mean(1)
        b.plot(
            x,
            mae * 1000,
            marker=["s", "o", "v", "^", "o", "x"][i],
            color=col,
            lw=2.7 if i == 4 else 1.65,
            linestyle="--" if i in [0, 3, 5] else "-",
            label=label,
            ms=5,
        )
        for j in range(5):
            rows.append(dict(method=k, n=paired.sum(), days=days[j], mae=mae[j]))
    csvout(D / "common.csv", rows)
    b.set_xticks(x, [f"{d} 天" for d in days[:5]])
    b.set_ylim(0, 40)
    b.set_xlabel("遮挡时长", labelpad=8)
    b.set_axisbelow(True)
    b.grid(axis="y", color="#dce6eb")
    b.legend(ncol=2, fontsize=8.3, frameon=False, loc="upper left", columnspacing=1)
    fig.text(
        0.045,
        0.078,
        "左图固定 800 个观测丰富的格日。右图只取六种方法在前五档都能预测的 496 个格日。",
        color=grey,
    )
    fig.text(
        0.045,
        0.034,
        "右图插值、距平和 ImputeFormer 使用 91 天上下文，MLP 初值、T1 和两种 CNN 使用 31 天。不同方法能访问的信息量不同。",
        color=grey,
        fontsize=9.3,
    )
    writefig(fig, "01_时间与空间支持")
    # Paired comparisons and explicit coverage.
    rows = []
    for j, day in enumerate(days):
        for k in ["same91", "CNN", "IF91", "T1", "CR"]:
            err = abs(z[k][j] - y)
            for i, t in [(1, 0), (2, 1), (3, 2), (4, 3), (4, 2), (6, 0), (5, 6)]:
                d = err[i] - err[t]
                ids = np.isfinite(d)
                if not ids.any():
                    continue
                lo, hi = interval(d[ids], z["block"][ids])
                rows.append(
                    dict(
                        method=k,
                        days=day,
                        a=[0, 2, 6, 12, 18, -1, -2][i],
                        b=[0, 2, 6, 12, 18, -1, -2][t],
                        n=ids.sum(),
                        delta=d[ids].mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    csvout(D / "paired_neighbors.csv", rows)
    with np.load(D / "natural.npz") as h:
        q = h["support"]
        counts = h["counts"]
        mask = h["mask"]
        layers = h["layers"]
    assert counts[2:].sum() == 49695142
    fig = plt.figure(figsize=(12, 5.6))
    fig.text(0.04, 0.91, "缺口越长，能从前后两端找到观测的机会越少", fontsize=17, weight="bold")
    fig.text(
        0.04,
        0.835,
        "2014—2019 年    /    MODIS 正式研究区    /    按完整缺口中的缺失格日计数",
        color=grey,
    )
    a = fig.add_axes([0.065, 0.23, 0.38, 0.47])
    a.set_title("A    前后均有中心观测的比例", loc="left", fontsize=12, weight="bold", pad=14)
    for j, (n, col) in enumerate(zip([31, 61, 91], [orange, "#5376aa", teal])):
        vals = 100 * q[2:, j, 3] / counts[2:].sum(1)
        a.plot(x, vals, marker="o", lw=2.3, color=col, label=f"{n} 天", ls=[":", "--", "-"][j])
    a.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    a.grid(axis="y", color="#dce6eb")
    a.set_xticks(x, names[2:])
    a.set_xlabel("真实缺口长度（天）")
    a.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.48, -0.44))
    b = fig.add_axes([0.515, 0.26, 0.45, 0.44])
    b.set_title(
        "B    91 天中心无值且当天邻域也无值", loc="left", fontsize=12, weight="bold", pad=13
    )
    grid = np.full(mask.shape, np.nan)
    grid[mask] = np.where(layers[0] > 0, layers[2] / np.maximum(1, layers[0]) * 100, -10)
    palette = LinearSegmentedColormap.from_list("poor", ["#e2f0e8", "#eaba67", "#a13d23"])
    palette.set_under("#c5cdd4")
    im = b.imshow(grid, cmap=palette, vmin=0, vmax=100, interpolation="nearest", aspect="auto")
    b.set_axis_off()
    bar = fig.colorbar(im, cax=fig.add_axes([0.54, 0.177, 0.39, 0.025]), orientation="horizontal")
    bar.set_ticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    fig.text(
        0.518,
        0.069,
        "各格内占 ≥30 天完整缺口格日的比例，灰色表示没有此类完整段。",
        fontsize=9.1,
        color=grey,
    )
    writefig(fig, "01b_真实缺口支持")
    print(
        "natural no anchor %", layers[1].sum() / layers[0].sum(), layers[2].sum() / layers[0].sum()
    )
    print("paired counts", paired.sum())


if __name__ == "__main__":
    first()
