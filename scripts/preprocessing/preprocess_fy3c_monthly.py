# -*- coding: utf-8 -*-
"""
FY-3C MWRI 土壤湿度整月数据预处理与分析
数据: 2020年1月, 31天, 升轨/降轨, EASE-Grid 25km
"""
import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import os
from pathlib import Path

# ============================================================
# 配置
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "FY3C_VSM_202001"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures"

# 自定义土壤湿度色带
colors = ['#8B4513', '#D2B48C', '#F4E4BC', '#9ACD32', '#4682B4', '#00008B']
cmap_sm = LinearSegmentedColormap.from_list('soil_moisture', colors, N=256)
cmap_sm.set_bad(color='#E8E8E8')


def process_data(raw, slope, intercept, fill_value, valid_range):
    """解码原始数据：缩放、掩码缺失值和无效值"""
    data = raw.astype(np.float64) * slope + intercept
    mask = (raw == fill_value) | (raw < valid_range[0]) | (raw > valid_range[1])
    return np.ma.masked_where(mask, data)


def load_month_data(data_dir):
    """加载整月所有HDF文件，返回升轨和降轨的3D数组 (时间, 行, 列)"""
    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.HDF')])
    print(f"找到 {len(files)} 个HDF文件")

    # 读取第一个文件获取维度
    with h5py.File(data_dir / files[0], 'r') as f:
        nlines = f.attrs['Data Lines'][0]
        npixels = f.attrs['Data Pixels'][0]
        slope = f['VSM_A'].attrs['Slope'][0]
        intercept = f['VSM_A'].attrs['Intercept'][0]
        fill_value = f['VSM_A'].attrs['FillValue'][0]
        valid_range = f['VSM_A'].attrs['valid_range']

    print(f"数据维度: {len(files)}天 x {nlines}行 x {npixels}列")
    print(f"缩放因子: {slope}, 填充值: {fill_value}")

    # 初始化3D数组
    vsm_a_all = np.ma.zeros((len(files), nlines, npixels))
    vsm_d_all = np.ma.zeros((len(files), nlines, npixels))
    dates = []

    for i, fname in enumerate(files):
        date = fname.split('_')[7]  # 提取日期 YYYYMMDD
        dates.append(date)
        with h5py.File(data_dir / fname, 'r') as f:
            vsm_a_all[i] = process_data(f['VSM_A'][:], slope, intercept, fill_value, valid_range)
            vsm_d_all[i] = process_data(f['VSM_D'][:], slope, intercept, fill_value, valid_range)
        if (i + 1) % 10 == 0:
            print(f"  已加载 {i+1}/{len(files)} 天")

    print(f"  全部加载完成")
    return vsm_a_all, vsm_d_all, dates


def analyze_month(vsm_a, vsm_d, dates):
    """整月统计分析"""
    print(f"\n{'='*75}")
    print(f"  FY-3C VSM 2020年1月 统计分析")
    print(f"{'='*75}")

    # 升轨统计
    valid_a = vsm_a.compressed()
    valid_d = vsm_d.compressed()

    print(f"\n  --- 升轨 (Ascending) ---")
    print(f"  总像元: {vsm_a.size:,}, 有效: {valid_a.size:,} ({100*valid_a.size/vsm_a.size:.1f}%)")
    print(f"  范围: [{valid_a.min():.4f}, {valid_a.max():.4f}]")
    print(f"  均值: {valid_a.mean():.4f}, 中位数: {np.median(valid_a):.4f}, 标准差: {valid_a.std():.4f}")

    print(f"\n  --- 降轨 (Descending) ---")
    print(f"  总像元: {vsm_d.size:,}, 有效: {valid_d.size:,} ({100*valid_d.size/vsm_d.size:.1f}%)")
    print(f"  范围: [{valid_d.min():.4f}, {valid_d.max():.4f}]")
    print(f"  均值: {valid_d.mean():.4f}, 中位数: {np.median(valid_d):.4f}, 标准差: {valid_d.std():.4f}")

    # 逐日有效像元数和均值
    print(f"\n  --- 逐日统计 (升轨) ---")
    daily_mean_a = []
    daily_valid_a = []
    for i, date in enumerate(dates):
        v = vsm_a[i].compressed()
        daily_mean_a.append(v.mean() if len(v) > 0 else np.nan)
        daily_valid_a.append(len(v))
        print(f"    {date}: 有效={len(v):,}, 均值={v.mean():.4f}" if len(v) > 0 else f"    {date}: 无数据")

    daily_mean_d = []
    daily_valid_d = []
    for i, date in enumerate(dates):
        v = vsm_d[i].compressed()
        daily_mean_d.append(v.mean() if len(v) > 0 else np.nan)
        daily_valid_d.append(len(v))

    # 月平均
    month_mean_a = np.ma.mean(vsm_a, axis=0)
    month_mean_d = np.ma.mean(vsm_d, axis=0)

    # 升轨降轨融合（取均值，缺测时用有数据的一侧）
    month_mean_combined = np.ma.zeros_like(month_mean_a)
    both = ~month_mean_a.mask & ~month_mean_d.mask
    a_only = ~month_mean_a.mask & month_mean_d.mask
    d_only = month_mean_a.mask & ~month_mean_d.mask
    month_mean_combined[both] = (month_mean_a[both] + month_mean_d[both]) / 2
    month_mean_combined[a_only] = month_mean_a[a_only]
    month_mean_combined[d_only] = month_mean_d[d_only]
    month_mean_combined.mask = ~(both | a_only | d_only)

    return {
        'daily_mean_a': np.array(daily_mean_a),
        'daily_mean_d': np.array(daily_mean_d),
        'daily_valid_a': np.array(daily_valid_a),
        'daily_valid_d': np.array(daily_valid_d),
        'month_mean_a': month_mean_a,
        'month_mean_d': month_mean_d,
        'month_mean_combined': month_mean_combined,
    }


def visualize(vsm_a, vsm_d, dates, stats):
    """生成可视化图"""
    fig = plt.figure(figsize=(22, 16))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.25)

    # 1. 升轨月平均
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(stats['month_mean_a'], cmap=cmap_sm, vmin=0, vmax=0.5, aspect='auto')
    ax1.set_title('FY3C VSM Ascending - Jan 2020 Mean', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Pixel')
    ax1.set_ylabel('Line')
    plt.colorbar(im1, ax=ax1, shrink=0.7, label='cm3/cm3')

    # 2. 降轨月平均
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(stats['month_mean_d'], cmap=cmap_sm, vmin=0, vmax=0.5, aspect='auto')
    ax2.set_title('FY3C VSM Descending - Jan 2020 Mean', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Pixel')
    ax2.set_ylabel('Line')
    plt.colorbar(im2, ax=ax2, shrink=0.7, label='cm3/cm3')

    # 3. 升轨降轨融合月平均
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(stats['month_mean_combined'], cmap=cmap_sm, vmin=0, vmax=0.5, aspect='auto')
    ax3.set_title('FY3C VSM Combined (A+D Mean) - Jan 2020', fontsize=11, fontweight='bold')
    ax3.set_xlabel('Pixel')
    ax3.set_ylabel('Line')
    plt.colorbar(im3, ax=ax3, shrink=0.7, label='cm3/cm3')

    # 4. 逐日均值时间序列
    ax4 = fig.add_subplot(gs[1, :])
    days = np.arange(1, len(dates) + 1)
    ax4.plot(days, stats['daily_mean_a'], 'b-o', markersize=4, linewidth=1.5, label='Ascending')
    ax4.plot(days, stats['daily_mean_d'], 'r-s', markersize=4, linewidth=1.5, label='Descending')
    ax4.set_title('Daily Mean Soil Moisture - Jan 2020 (FY3C MWRI)', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Day of January')
    ax4.set_ylabel('Soil Moisture (cm3/cm3)')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(np.arange(1, 32, 2))

    # 5. 逐日有效像元数
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.bar(days - 0.2, stats['daily_valid_a'] / 1000, width=0.4, color='#4682B4', alpha=0.7, label='Ascending')
    ax5.bar(days + 0.2, stats['daily_valid_d'] / 1000, width=0.4, color='#D2691E', alpha=0.7, label='Descending')
    ax5.set_title('Daily Valid Pixel Count', fontsize=11, fontweight='bold')
    ax5.set_xlabel('Day of January')
    ax5.set_ylabel('Valid Pixels (x1000)')
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3, axis='y')
    ax5.set_xticks(np.arange(1, 32, 5))

    # 6. 直方图（升轨vs降轨，月平均）
    ax6 = fig.add_subplot(gs[2, 1])
    ma = stats['month_mean_a'].compressed()
    md = stats['month_mean_d'].compressed()
    ax6.hist(ma, bins=50, alpha=0.6, color='#4682B4', density=True, label='Ascending')
    ax6.hist(md, bins=50, alpha=0.6, color='#D2691E', density=True, label='Descending')
    ax6.axvline(np.mean(ma), color='#4682B4', linestyle='--', linewidth=1)
    ax6.axvline(np.mean(md), color='#D2691E', linestyle='--', linewidth=1)
    ax6.set_title('Monthly Mean Distribution', fontsize=11, fontweight='bold')
    ax6.set_xlabel('Soil Moisture (cm3/cm3)')
    ax6.set_ylabel('Density')
    ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3)

    # 7. 升轨降轨散点（月平均，共同有效像元）
    ax7 = fig.add_subplot(gs[2, 2])
    both = ~stats['month_mean_a'].mask & ~stats['month_mean_d'].mask
    if both.sum() > 0:
        idx = np.random.choice(both.sum(), min(30000, both.sum()), replace=False)
        a_s = stats['month_mean_a'][both][idx]
        d_s = stats['month_mean_d'][both][idx]
        ax7.scatter(d_s, a_s, s=1, alpha=0.3, color='#2E8B57')
        corr = np.corrcoef(stats['month_mean_a'][both], stats['month_mean_d'][both])[0, 1]
    ax7.plot([0, 0.5], [0, 0.5], 'r--', linewidth=1.5, label='1:1')
    ax7.set_title(f'Asc vs Desc (r={corr:.3f})', fontsize=11, fontweight='bold')
    ax7.set_xlabel('Descending VSM')
    ax7.set_ylabel('Ascending VSM')
    ax7.set_xlim(0, 0.5)
    ax7.set_ylim(0, 0.5)
    ax7.legend(fontsize=9)
    ax7.grid(True, alpha=0.3)

    plt.suptitle('FY-3C MWRI Soil Moisture (VSM) - January 2020 Monthly Analysis',
                 fontsize=15, fontweight='bold', y=0.98)

    output_path = OUTPUT_DIR / "fy3c_vsm_202001_monthly_analysis.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\n可视化图已保存: {output_path}")
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. 加载数据
    print("=" * 75)
    print("  FY-3C VSM 2020年1月 数据加载")
    print("=" * 75)
    vsm_a, vsm_d, dates = load_month_data(DATA_DIR)

    # 2. 统计分析
    stats = analyze_month(vsm_a, vsm_d, dates)

    # 3. 可视化
    visualize(vsm_a, vsm_d, dates, stats)

    print(f"\n{'='*75}")
    print("  分析完成!")
    print(f"{'='*75}")


if __name__ == "__main__":
    main()
