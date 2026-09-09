# -*- coding: utf-8 -*-
import sys
# 修复Windows控制台中文乱码：强制stdout/stderr使用UTF-8编码
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

#fy3c单日vsm preview
import h5py
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  

PROJECT_ROOT = Path(__file__).resolve().parents[2]
filepath = PROJECT_ROOT / "data" / "FY3C_VSM_2020_1.1-2" / "FY3C_MWRIX_GBAL_L2_VSM_MLT_ESD_20200101_POAD_025KM_MS.HDF"

with h5py.File(filepath, 'r') as f:
    # 读取数据集
    vsm_a_raw = f['VSM_A'][:]
    vsm_d_raw = f['VSM_D'][:]
    
    # 读取属性
    slope = f['VSM_A'].attrs['Slope'][0]
    intercept = f['VSM_A'].attrs['Intercept'][0]
    fill_value = f['VSM_A'].attrs['FillValue'][0]
    valid_range = f['VSM_A'].attrs['valid_range']
    
    # 读取地理属性
    left_bottom_x = f.attrs['Left-Bottom X'][0]
    left_bottom_y = f.attrs['Left-Bottom Y'][0]
    right_top_x = f.attrs['Right-Top X'][0]
    right_top_y = f.attrs['Right-Top Y'][0]
    nlines = f.attrs['Data Lines'][0]
    npixels = f.attrs['Data Pixels'][0]

print("=" * 70)
print("数据基本信息")
print("=" * 70)
print(f"数据维度: {nlines} 行 x {npixels} 列")
print(f"地理范围: 经度 [{left_bottom_x}, {right_top_x}], 纬度 [{left_bottom_y}, {right_top_y}]")
print(f"分辨率: 25km (EASE-Grid投影)")
print(f"缩放因子 Slope: {slope}")
print(f"截距 Intercept: {intercept}")
print(f"填充值 FillValue: {fill_value}")
print(f"有效值范围(原始): {valid_range}")
print(f"有效值范围(物理): [{valid_range[0]*slope}, {valid_range[1]*slope}] cm3/cm3")

# 应用缩放和掩码
def process_data(raw, slope, intercept, fill_value, valid_range):
    """处理原始数据：缩放、掩码缺失值和无效值"""
    data = raw.astype(np.float64) * slope + intercept
    mask = (raw == fill_value) | (raw < valid_range[0]) | (raw > valid_range[1])
    data_masked = np.ma.masked_where(mask, data)
    return data_masked

vsm_a = process_data(vsm_a_raw, slope, intercept, fill_value, valid_range)
vsm_d = process_data(vsm_d_raw, slope, intercept, fill_value, valid_range)

print("\n" + "=" * 70)
print("升轨土壤湿度 (VSM_A) 统计")
print("=" * 70)
valid_a = vsm_a.compressed()
print(f"有效像元数: {len(valid_a)} / {vsm_a.size} ({100*len(valid_a)/vsm_a.size:.1f}%)")
print(f"缺失/无效像元数: {vsm_a.size - len(valid_a)}")
print(f"最小值: {valid_a.min():.4f} cm3/cm3")
print(f"最大值: {valid_a.max():.4f} cm3/cm3")
print(f"平均值: {valid_a.mean():.4f} cm3/cm3")
print(f"中位数: {np.median(valid_a):.4f} cm3/cm3")
print(f"标准差: {valid_a.std():.4f} cm3/cm3")

print("\n" + "=" * 70)
print("降轨土壤湿度 (VSM_D) 统计")
print("=" * 70)
valid_d = vsm_d.compressed()
print(f"有效像元数: {len(valid_d)} / {vsm_d.size} ({100*len(valid_d)/vsm_d.size:.1f}%)")
print(f"缺失/无效像元数: {vsm_d.size - len(valid_d)}")
print(f"最小值: {valid_d.min():.4f} cm3/cm3")
print(f"最大值: {valid_d.max():.4f} cm3/cm3")
print(f"平均值: {valid_d.mean():.4f} cm3/cm3")
print(f"中位数: {np.median(valid_d):.4f} cm3/cm3")
print(f"标准差: {valid_d.std():.4f} cm3/cm3")

# 升轨降轨对比
both_valid = ~vsm_a.mask & ~vsm_d.mask
if both_valid.sum() > 0:
    diff = vsm_a[both_valid] - vsm_d[both_valid]
    print("\n" + "=" * 70)
    print("升轨 vs 降轨 差异统计 (共同有效像元)")
    print("=" * 70)
    print(f"共同有效像元数: {both_valid.sum()}")
    print(f"差异均值: {diff.mean():.4f} cm3/cm3")
    print(f"差异标准差: {diff.std():.4f} cm3/cm3")
    print(f"相关系数: {np.corrcoef(vsm_a[both_valid], vsm_d[both_valid])[0,1]:.4f}")

# 自定义土壤湿度色带 (棕->黄->绿->蓝)
colors = ['#8B4513', '#D2B48C', '#F4E4BC', '#90EE90', '#4682B4', '#00008B']
cmap_sm = LinearSegmentedColormap.from_list('soil_moisture', colors, N=256)
cmap_sm.set_bad(color='#D3D3D3')  # 缺失值为浅灰色

# 可视化
fig, axes = plt.subplots(2, 2, figsize=(18, 12))

# 升轨空间分布
ax1 = axes[0, 0]
im1 = ax1.imshow(vsm_a, cmap=cmap_sm, vmin=0, vmax=0.5, aspect='auto')
ax1.set_title('FY3C VSM - Ascending (升轨) - 2020-01-01', fontsize=12, fontweight='bold')
ax1.set_xlabel('Pixel (Column)')
ax1.set_ylabel('Line (Row)')
plt.colorbar(im1, ax=ax1, label='Soil Moisture (cm3/cm3)', shrink=0.8)

# 降轨空间分布
ax2 = axes[0, 1]
im2 = ax2.imshow(vsm_d, cmap=cmap_sm, vmin=0, vmax=0.5, aspect='auto')
ax2.set_title('FY3C VSM - Descending (降轨) - 2020-01-01', fontsize=12, fontweight='bold')
ax2.set_xlabel('Pixel (Column)')
ax2.set_ylabel('Line (Row)')
plt.colorbar(im2, ax=ax2, label='Soil Moisture (cm3/cm3)', shrink=0.8)

# 直方图
ax3 = axes[1, 0]
ax3.hist(valid_a, bins=50, alpha=0.6, label='Ascending', color='#4682B4', density=True)
ax3.hist(valid_d, bins=50, alpha=0.6, label='Descending', color='#D2691E', density=True)
ax3.set_title('Soil Moisture Distribution Histogram', fontsize=12, fontweight='bold')
ax3.set_xlabel('Soil Moisture (cm3/cm3)')
ax3.set_ylabel('Density')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 升轨降轨散点对比
ax4 = axes[1, 1]
if both_valid.sum() > 0:
    # 采样避免点过多
    idx = np.random.choice(both_valid.sum(), min(50000, both_valid.sum()), replace=False)
    a_sample = vsm_a[both_valid][idx]
    d_sample = vsm_d[both_valid][idx]
    ax4.scatter(d_sample, a_sample, s=1, alpha=0.3, color='#2E8B57')
    ax4.plot([0, 0.5], [0, 0.5], 'r--', label='1:1 line')
    ax4.set_title('Ascending vs Descending Scatter', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Descending VSM (cm3/cm3)')
    ax4.set_ylabel('Ascending VSM (cm3/cm3)')
    ax4.legend()
    ax4.set_xlim(0, 0.5)
    ax4.set_ylim(0, 0.5)
    ax4.grid(True, alpha=0.3)

plt.tight_layout()
output_path = PROJECT_ROOT / "outputs" / "figures" / "fy3c_vsm_preview_20200101.png"
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n可视化图像已保存: {output_path}")
plt.close()

# 按纬度带统计（粗略，按行号近似纬度）
print("\n" + "=" * 70)
print("按纬度带统计 (升轨 VSM_A)")
print("=" * 70)
lat_bands = [
    ("北极 (行 0-100)", 0, 100),
    ("北温带 (行 100-250)", 100, 250),
    ("热带 (行 250-340)", 250, 340),
    ("南温带 (行 340-490)", 340, 490),
    ("南极 (行 490-586)", 490, 586),
]
for name, start, end in lat_bands:
    band_data = vsm_a[start:end, :].compressed()
    if len(band_data) > 0:
        print(f"{name}: 均值={band_data.mean():.4f}, 有效率={100*len(band_data)/(vsm_a[start:end,:].size):.1f}%")
    else:
        print(f"{name}: 无有效数据")
