"""Single summary figure for historical FY-3C reconstruction calibration."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

D = Path(__file__).resolve().parents[2]/"outputs/experiments/fy3c_trust_v1"
with (D/"details/scores.csv").open(encoding="utf-8-sig") as f:
    r = {row["group"]:row for row in csv.DictReader(f)}
font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
plt.rcParams.update({"font.family":[font,"DejaVu Sans"],"font.size":11,"text.color":"#162d40",
                      "axes.labelcolor":"#38536a","xtick.color":"#38536a","ytick.color":"#38536a"})
fig,axes = plt.subplots(1,2,figsize=(12,5.4))
fig.subplots_adjust(left=.077,right=.961,bottom=.24,top=.69,wspace=.26)
fig.text(.045,.89,"FY-3C   |   预测区间越宽，实际填补误差越大",size=20,weight="bold")
fig.text(.045,.80,"2019 年空间留出区    /    49,183 条可估记录    /    按 2018 年校准集的预测区间宽度分成五档",color="#496378")
x = np.arange(5)
v = lambda k: np.array([float(r[f"tier{j}"][k]) for j in range(1,6)])
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dce5ea")
    ax.set_xticks(x,["最窄","较窄","中等","较宽","最宽"])
    ax.tick_params(length=0,pad=7)
a,b=axes
a.set_title("A    实际 MAE（cm³/cm³）",loc="left",pad=13)
a.bar(x,v("mae"),color=["#80cabb","#4cad9a","#298c84","#116d71","#144c61"],width=.66)
a.set_ylim(0,.04)
for i,y in enumerate(v("mae")):
    a.text(i,y+.001,f"{y:.4f}",ha="center",size=10)
b.set_title("B    90% 预测区间实际覆盖率（%）",loc="left",pad=13)
b.axhline(90,color="#c4772c",ls="--")
b.plot(x,100*v("hit"),marker="o",color="#126e73",lw=2)
b.set_ylim(82,98)
b.set_xlim(-.4,4.4)
b.set_yticks([82,86,90,94,98])
for i,y in enumerate(100*v("hit")):
    b.text(i,y+(.95 if y>=90 else -1.9),f"{y:.1f}%",ha="center")
fig.text(.045,.085,"各档实际记录数     "+"     /     ".join(f"{int(x):,}" for x in v("n"))+"          总体覆盖率 90.45%",color="#496378")
fig.text(.045,.028,"参考值为人工隐藏的卫星观测。区间反映模拟缺口下的重建误差，尚未用地面站点核验。",size=10,color="#496378")
fig.savefig(D/"区间校准.png",dpi=150)
