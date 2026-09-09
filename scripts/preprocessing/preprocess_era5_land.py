# -*- coding: utf-8 -*-
"""
ERA5-Land 土壤湿度数据预处理与信息查看
数据: Volumetric soil water layer 1 (0-7cm), 日平均, 2020年1月, 全球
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
from pathlib import Path

# ============================================================
# 配置
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "ERA5_Land"
FILE = DATA_DIR / "ERA5-Land_vswl1_daily_mean_202001_global.nc"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures"

# 自定义土壤湿度色带
colors = ['#8B4513', '#D2B48C', '#F4E4BC', '#9ACD32', '#4682B4', '#00008B']
cmap_sm = LinearSegmentedColormap.from_list('soil_moisture', colors, N=256)
cmap_sm.set_bad(color='#E8E8E8')


def inspect_file(filepath):
    """查看NetCDF文件的完整结构和元数据"""
    print("=" * 75)
    print("  ERA5-Land 数据文件信息")
    print("=" * 75)
    print(f"  文件: {filepath.name}")
    print(f"  大小: {filepath.stat().st_size / 1024 / 1024:.2f} MB")

    with h5py.File(filepath, 'r') as f:
        # 全局属性
        print(f"\n--- 全局属性 ---")
        for key, val in f.attrs.items():
            if isinstance(val, bytes):
                val = val.decode('utf-8', errors='replace')
            print(f"  {key}: {val}")

        # 所有变量
        print(f"\n--- 变量列表 ---")
        def show(name, obj):
            if isinstance(obj, h5py.Dataset):
                dims = obj.shape
                dtype = obj.dtype
                attrs = dict(obj.attrs)
                # 解码bytes属性
                for k, v in attrs.items():
                    if isinstance(v, bytes):
                        attrs[k] = v.decode('utf-8', errors='replace')
                print(f"  {name}: shape={dims}, dtype={dtype}")
                for k, v in attrs.items():
                    print(f"      {k}: {v}")
        f.visititems(show)

    return True


def load_data(filepath):
    """加载数据到内存，并将经度从0-360转换为-180~180"""
    with h5py.File(filepath, 'r') as f:
        var_name = 'swvl1' if 'swvl1' in f else list(f.keys())[0]
        time_name = 'valid_time' if 'valid_time' in f else 'time'
        data = f[var_name][:]
        time = f[time_name][:]
        lat = f['latitude'][:]
        lon = f['longitude'][:]

        time_units = ''
        if 'units' in f[time_name].attrs:
            tu = f[time_name].attrs['units']
            time_units = tu.decode() if isinstance(tu, bytes) else tu

    # 经度转换: 0~360 -> -180~180
    print("  经度转换: 0~360 -> -180~180 ...")
    lon_180 = lon.copy()
    lon_180[lon_180 > 180] -= 360
    sort_idx = np.argsort(lon_180)
    lon = lon_180[sort_idx]
    data = data[:, :, sort_idx]

    return data, time, lat, lon, var_name, time_units


def analyze_statistics(data, var_name):
    """数据统计分析"""
    print(f"\n{'=' * 75}")
    print(f"  变量 {var_name} 统计分析")
    print(f"{'=' * 75}")

    # 处理缺测值（ERA5用NaN表示缺测）
    valid_mask = ~np.isnan(data)
    valid_data = data[valid_mask]

    print(f"  数据维度: {data.shape} (时间 x 纬度 x 经度)")
    print(f"  总像元数: {data.size:,}")
    print(f"  有效像元数: {valid_data.size:,} ({100*valid_data.size/data.size:.1f}%)")
    print(f"  缺测像元数: {data.size - valid_data.size:,}")
    print(f"  最小值: {np.nanmin(data):.6f} m3/m3")
    print(f"  最大值: {np.nanmax(data):.6f} m3/m3")
    print(f"  平均值: {np.nanmean(data):.6f} m3/m3")
    print(f"  中位数: {np.nanmedian(data):.6f} m3/m3")
    print(f"  标准差: {np.nanstd(data):.6f} m3/m3")

    # 按时间统计
    print(f"\n  --- 逐日统计 ---")
    daily_mean = np.nanmean(data, axis=(1, 2))
    daily_std = np.nanstd(data, axis=(1, 2))
    for i in range(len(daily_mean)):
        print(f"    Day {i+1:2d}: mean={daily_mean[i]:.4f}, std={daily_std[i]:.4f}")

    # 按纬度带统计
    print(f"\n  --- 按纬度带统计 (1月平均) ---")
    jan_mean = np.nanmean(data, axis=0)
    lat_bands = [
        ("90°N-60°N (北极)", 0, 300),
        ("60°N-30°N (北温带)", 300, 600),
        ("30°N-0° (北热带)", 600, 900),
        ("0°-30°S (南热带)", 900, 1200),
        ("30°S-60°S (南温带)", 1200, 1500),
        ("60°S-90°S (南极)", 1500, 1801),
    ]
    for name, start, end in lat_bands:
        band = jan_mean[start:end, :]
        valid = band[~np.isnan(band)]
        if len(valid) > 0:
            print(f"    {name}: mean={valid.mean():.4f}, valid%={100*len(valid)/band.size:.1f}%")

    return daily_mean, jan_mean


def visualize(data, lat, lon, daily_mean, jan_mean, var_name):
    """生成可视化图"""
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25)

    # 1. 1月平均空间分布
    ax1 = fig.add_subplot(gs[0, :])
    im1 = ax1.imshow(jan_mean, cmap=cmap_sm, vmin=0, vmax=0.7,
                     extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                     aspect='auto', origin='upper')
    ax1.set_title('ERA5-Land Volumetric Soil Water Layer 1 - January 2020 Mean',
                  fontsize=13, fontweight='bold')
    ax1.set_xlabel('Longitude (°E)')
    ax1.set_ylabel('Latitude (°N)')
    ax1.set_xticks(np.arange(-180, 181, 30))
    ax1.set_yticks(np.arange(-90, 91, 30))
    ax1.grid(True, alpha=0.3, linestyle='--')
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8, pad=0.02)
    cbar1.set_label('Soil Water (m3/m3)', fontsize=11)

    # 2. 第1天空间分布
    ax2 = fig.add_subplot(gs[1, 0])
    im2 = ax2.imshow(data[0], cmap=cmap_sm, vmin=0, vmax=0.7,
                     extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                     aspect='auto', origin='upper')
    ax2.set_title('Day 1 (2020-01-01)', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Longitude (°E)')
    ax2.set_ylabel('Latitude (°N)')
    ax2.set_xticks(np.arange(-180, 181, 60))
    ax2.set_yticks(np.arange(-90, 91, 30))
    plt.colorbar(im2, ax=ax2, shrink=0.7)

    # 3. 第15天空间分布
    ax3 = fig.add_subplot(gs[1, 1])
    im3 = ax3.imshow(data[14], cmap=cmap_sm, vmin=0, vmax=0.7,
                     extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                     aspect='auto', origin='upper')
    ax3.set_title('Day 15 (2020-01-15)', fontsize=11, fontweight='bold')
    ax3.set_xlabel('Longitude (°E)')
    ax3.set_ylabel('Latitude (°N)')
    ax3.set_xticks(np.arange(-180, 181, 60))
    ax3.set_yticks(np.arange(-90, 91, 30))
    plt.colorbar(im3, ax=ax3, shrink=0.7)

    # 4. 逐日均值时间序列
    ax4 = fig.add_subplot(gs[2, 0])
    days = np.arange(1, len(daily_mean) + 1)
    ax4.plot(days, daily_mean, 'b-o', markersize=4, linewidth=1.5, label='Global mean')
    ax4.fill_between(days, daily_mean - np.nanstd(data, axis=(1, 2)),
                     daily_mean + np.nanstd(data, axis=(1, 2)),
                     alpha=0.2, color='blue', label='±1 std')
    ax4.set_title('Daily Global Mean Soil Water - Jan 2020', fontsize=11, fontweight='bold')
    ax4.set_xlabel('Day of January')
    ax4.set_ylabel('Soil Water (m3/m3)')
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(np.arange(1, 32, 3))

    # 5. 直方图
    ax5 = fig.add_subplot(gs[2, 1])
    valid_flat = data[~np.isnan(data)].flatten()
    # 采样避免过多
    if len(valid_flat) > 500000:
        idx = np.random.choice(len(valid_flat), 500000, replace=False)
        valid_flat = valid_flat[idx]
    ax5.hist(valid_flat, bins=60, color='#4682B4', alpha=0.7, density=True, edgecolor='white')
    ax5.axvline(np.mean(valid_flat), color='red', linestyle='--', linewidth=1.5,
                label=f'Mean={np.mean(valid_flat):.3f}')
    ax5.set_title('Soil Water Distribution Histogram (Jan 2020)', fontsize=11, fontweight='bold')
    ax5.set_xlabel('Soil Water (m3/m3)')
    ax5.set_ylabel('Density')
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)

    plt.suptitle('ERA5-Land Volumetric Soil Water Layer 1 (0-7cm) - January 2020',
                 fontsize=15, fontweight='bold', y=0.98)

    output_path = OUTPUT_DIR / "era5_land_vswl1_202001_preview.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\n可视化图已保存: {output_path}")
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not FILE.exists():
        print(f"错误: 文件不存在 {FILE}")
        sys.exit(1)

    # 1. 查看文件结构
    inspect_file(FILE)

    # 2. 加载数据
    print(f"\n{'=' * 75}")
    print("  加载数据...")
    data, time, lat, lon, var_name, time_units = load_data(FILE)
    print(f"  变量名: {var_name}")
    print(f"  时间单位: {time_units}")
    print(f"  时间范围: {time[0]} ~ {time[-1]} (共{len(time)}步)")
    print(f"  纬度: {lat.min():.2f} ~ {lat.max():.2f} ({len(lat)}点)")
    print(f"  经度: {lon.min():.2f} ~ {lon.max():.2f} ({len(lon)}点)")
    print(f"  空间分辨率: 约{abs(lat[1]-lat[0]):.2f}° x {abs(lon[1]-lon[0]):.2f}°")

    # 3. 统计分析
    daily_mean, jan_mean = analyze_statistics(data, var_name)

    # 4. 可视化
    visualize(data, lat, lon, daily_mean, jan_mean, var_name)

    print(f"\n{'=' * 75}")
    print("  预处理完成!")
    print(f"{'=' * 75}")


if __name__ == "__main__":
    main()
