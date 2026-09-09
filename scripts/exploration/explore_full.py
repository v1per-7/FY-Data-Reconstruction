import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
data_dir = PROJECT_ROOT / "data" / "FY3C_VSM_2020_1.1-2"
files = sorted([f for f in os.listdir(data_dir) if f.endswith('.HDF')])

def process_data(raw, slope, intercept, fill_value, valid_range):
    data = raw.astype(np.float64) * slope + intercept
    mask = (raw == fill_value) | (raw < valid_range[0]) | (raw > valid_range[1])
    return np.ma.masked_where(mask, data)

# 自定义色带
colors = ['#8B4513', '#D2B48C', '#F4E4BC', '#9ACD32', '#4682B4', '#00008B']
cmap_sm = LinearSegmentedColormap.from_list('soil_moisture', colors, N=256)
cmap_sm.set_bad(color='#E8E8E8')

all_data = {}
for fname in files:
    fpath = os.path.join(data_dir, fname)
    date = fname.split('_')[7]  # 提取日期
    with h5py.File(fpath, 'r') as f:
        slope = f['VSM_A'].attrs['Slope'][0]
        intercept = f['VSM_A'].attrs['Intercept'][0]
        fill_value = f['VSM_A'].attrs['FillValue'][0]
        valid_range = f['VSM_A'].attrs['valid_range']
        vsm_a = process_data(f['VSM_A'][:], slope, intercept, fill_value, valid_range)
        vsm_d = process_data(f['VSM_D'][:], slope, intercept, fill_value, valid_range)
    all_data[date] = {'A': vsm_a, 'D': vsm_d}
    print(f"Loaded {date}: A valid={vsm_a.compressed().size}, D valid={vsm_d.compressed().size}")

fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.3)

# 两行空间分布图 (Day1 A, Day1 D, Day2 A, Day2 D)
dates = sorted(all_data.keys())
for i, date in enumerate(dates):
    for j, (orbit, label) in enumerate([('A', 'Ascending'), ('D', 'Descending')]):
        ax = fig.add_subplot(gs[i, j])
        data = all_data[date][orbit]
        im = ax.imshow(data, cmap=cmap_sm, vmin=0, vmax=0.5, aspect='auto')
        ax.set_title(f'FY3C VSM {label} - {date[:4]}-{date[4:6]}-{date[6:]}', 
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('Pixel')
        ax.set_ylabel('Line')
        if j == 1:
            plt.colorbar(im, ax=ax, label='cm3/cm3', shrink=0.8)

# 直方图对比
ax_hist = fig.add_subplot(gs[2, 0:2])
for date in dates:
    for orbit, color, alpha in [('A', '#4682B4', 0.5), ('D', '#D2691E', 0.5)]:
        valid = all_data[date][orbit].compressed()
        ax_hist.hist(valid, bins=50, alpha=alpha, label=f'{date} {orbit}', 
                     color=color, density=True)
ax_hist.set_title('Soil Moisture Distribution', fontsize=12, fontweight='bold')
ax_hist.set_xlabel('Soil Moisture (cm3/cm3)')
ax_hist.set_ylabel('Density')
ax_hist.legend(fontsize=9)
ax_hist.grid(True, alpha=0.3)
ax_hist.set_xlim(-0.02, 0.55)

# 升轨降轨散点图 (Day1)
ax_scat = fig.add_subplot(gs[2, 2])
date = dates[0]
both = ~all_data[date]['A'].mask & ~all_data[date]['D'].mask
if both.sum() > 0:
    idx = np.random.choice(both.sum(), min(30000, both.sum()), replace=False)
    ax_scat.scatter(all_data[date]['D'][both][idx], all_data[date]['A'][both][idx], 
                    s=1, alpha=0.3, color='#2E8B57')
    corr = np.corrcoef(all_data[date]['A'][both], all_data[date]['D'][both])[0,1]
ax_scat.plot([0, 0.5], [0, 0.5], 'r--', linewidth=1.5)
ax_scat.set_title(f'Asc vs Desc (r={corr:.3f})', fontsize=12, fontweight='bold')
ax_scat.set_xlabel('Descending VSM')
ax_scat.set_ylabel('Ascending VSM')
ax_scat.set_xlim(0, 0.5)
ax_scat.set_ylim(0, 0.5)
ax_scat.grid(True, alpha=0.3)

# 统计信息文本框
ax_text = fig.add_subplot(gs[2, 3])
ax_text.axis('off')
stats_text = "Data Summary\n" + "="*30 + "\n"
stats_text += f"Satellite: FY-3C (MWRI)\n"
stats_text += f"Projection: EASE-Grid 25km\n"
stats_text += f"Grid: 586 x 1383\n\n"
for date in dates:
    a = all_data[date]['A'].compressed()
    d = all_data[date]['D'].compressed()
    stats_text += f"{date}:\n"
    stats_text += f"  Asc:  mean={a.mean():.3f}, valid={100*a.size/(586*1383):.1f}%\n"
    stats_text += f"  Desc: mean={d.mean():.3f}, valid={100*d.size/(586*1383):.1f}%\n\n"
stats_text += "Value range: 0 - 0.5 cm3/cm3\n"
stats_text += "Fill value: -999\n"
stats_text += "Scale factor: 0.001"
ax_text.text(0.05, 0.95, stats_text, transform=ax_text.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#F5F5F5', alpha=0.8))

plt.suptitle('FY-3C MWRI Soil Moisture (VSM) - Preliminary Data Exploration', 
             fontsize=15, fontweight='bold', y=0.98)

output_path = PROJECT_ROOT / "outputs" / "figures" / "fy3c_vsm_exploration.png"
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.close()

# 打印详细统计
print("\n" + "="*70)
print("DETAILED STATISTICS")
print("="*70)
for date in dates:
    print(f"\n--- {date} ---")
    for orbit, label in [('A', 'Ascending'), ('D', 'Descending')]:
        v = all_data[date][orbit].compressed()
        print(f"  {label}: count={v.size}, min={v.min():.4f}, max={v.max():.4f}, "
              f"mean={v.mean():.4f}, median={np.median(v):.4f}, std={v.std():.4f}")
