"""Explore raw FY-3C VSM by day, month and meteorological season.

Default: July 2019 daily triptychs, January/April/July monthly triptychs,
and four seasonal composite maps. Winter is Dec 2018--Feb 2019.
Input observations are decoded independently per orbit and file. Period
composites average daily composites, rather than averaging orbit period means.
No imputation, coordinate inference or model training is performed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, timedelta
import json
from pathlib import Path
import re
import sys
import time

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATE_RE = re.compile(r'_(\d{8})_')
TRACKS = ('ascending', 'descending', 'combined')
LABELS = ('升轨 A', '降轨 D', '两轨合成')
COLORS = ['#8b4513', '#d2b48c', '#f4e4bc', '#9acd32', '#4682b4', '#00008b']
CMAP = LinearSegmentedColormap.from_list('fy_vsm', COLORS, N=256)
CMAP.set_bad('#ededed')


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def month_bounds(year, month):
    first = date(year, month, 1)
    end = date(year + (month == 12), 1 if month == 12 else month + 1, 1)
    return first, end - timedelta(days=1)


def dates_between(first, last):
    return [first + timedelta(days=i) for i in range((last-first).days+1)]


def discover_files(data_root, years):
    files = {}
    for year in sorted(years):
        folder = data_root / f'FY3C_VSM_{year}'
        if not folder.is_dir():
            raise FileNotFoundError(f'缺少FY年度数据目录：{folder}')
        for path in sorted(folder.glob('*.HDF')):
            match = DATE_RE.search(path.name)
            if match is None:
                continue
            current = date.fromisoformat(f'{match[1][:4]}-{match[1][4:6]}-{match[1][6:]}')
            if current in files:
                raise ValueError(f'同一天存在多个输入文件：{files[current]} / {path}')
            files[current] = path
    return files


def read_day(path):
    arrays, metadata = [], {}
    with h5py.File(path, 'r') as handle:
        for name in ('VSM_A', 'VSM_D'):
            ds = handle[name]
            raw = ds[:]
            fill = np.asarray(ds.attrs['FillValue']).item()
            low, high = np.asarray(ds.attrs['valid_range']).ravel()
            slope = float(np.asarray(ds.attrs['Slope']).item())
            intercept = float(np.asarray(ds.attrs['Intercept']).item())
            valid = (raw != fill) & (raw >= low) & (raw <= high)
            values = np.where(valid, raw.astype(np.float64)*slope+intercept, np.nan)
            arrays.append(values)
            metadata[name] = dict(fill_value=int(fill), raw_valid_range=[int(low), int(high)],
                                  slope=slope, intercept=intercept,
                                  units=str(ds.attrs['units']), shape=list(ds.shape))
        if arrays[0].shape != arrays[1].shape:
            raise ValueError(f'两轨形状不一致：{path}')
    a, d = arrays
    av, dv = np.isfinite(a), np.isfinite(d)
    combined = np.full(a.shape, np.nan)
    both = av & dv
    combined[both] = (a[both]+d[both])*.5
    combined[av & ~dv] = a[av & ~dv]
    combined[dv & ~av] = d[dv & ~av]
    return (a, d, combined), metadata


def finite_summary(values, counts=None):
    valid = values[np.isfinite(values)]
    info = dict(valid_pixels=len(valid), grid_pixels=values.size,
                grid_coverage_percent=float(100*len(valid)/values.size))
    if len(valid):
        info.update(mean=float(valid.mean()), min=float(valid.min()), max=float(valid.max()))
    else:
        info.update(mean=None, min=None, max=None)
    if counts is not None:
        n = counts[counts > 0]
        info.update(valid_days_min=int(n.min()) if len(n) else 0,
                    valid_days_median=float(np.median(n)) if len(n) else 0.,
                    valid_days_max=int(n.max()) if len(n) else 0,
                    pixels_with_1_or_2_days=int(((counts > 0) & (counts <= 2)).sum()))
    return info


@dataclass
class Period:
    key: str
    label: str
    first: date
    last: date
    monthly: bool
    sums: np.ndarray | None = None
    counts: np.ndarray | None = None
    dates_read: list = field(default_factory=list)
    both_days: np.ndarray | None = None

    def add(self, current, arrays):
        if self.sums is None:
            self.sums = np.zeros((3, *arrays[0].shape), np.float64)
            self.counts = np.zeros(self.sums.shape, np.uint16)
            self.both_days = np.zeros(arrays[0].shape, np.uint16)
        for i, values in enumerate(arrays):
            valid = np.isfinite(values)
            self.sums[i] += np.where(valid, values, 0)
            self.counts[i] += valid.astype(np.uint16)
        self.both_days += (np.isfinite(arrays[0]) & np.isfinite(arrays[1])).astype(np.uint16)
        self.dates_read.append(current)

    def means(self):
        if self.sums is None:
            raise ValueError(f'{self.label}没有可读取的观测文件')
        return np.divide(self.sums, self.counts, out=np.full_like(self.sums, np.nan), where=self.counts > 0)


def select_difference_examples(a, d, threshold, maximum=3, separation=90):
    paired = np.isfinite(a) & np.isfinite(d)
    difference = np.where(paired, np.abs(a-d), np.nan)
    flagged = paired & (difference >= threshold)
    positions = np.argwhere(flagged)
    if not len(positions):
        return flagged, []
    order = np.argsort(-difference[flagged], kind='stable')
    selected = []
    for index in order:
        row, col = map(int, positions[index])
        if any((row-item['row'])**2+(col-item['column'])**2 < separation**2 for item in selected):
            continue
        selected.append(dict(number=len(selected)+1, row=row, column=col,
                             ascending=float(a[row, col]), descending=float(d[row, col]),
                             a_minus_d=float(a[row, col]-d[row, col])))
        if len(selected) == maximum:
            break
    return flagged, selected


def add_map(ax, values, title):
    image = ax.imshow(values, origin='upper', cmap=CMAP, vmin=0, vmax=.5,
                      interpolation='nearest', aspect='equal', rasterized=True)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel('FY原生网格列号', fontsize=10)
    ax.set_ylabel('原生行号（第0行在上）', fontsize=10)
    ax.tick_params(labelsize=9)
    return image


def triptych(arrays, title, output, *, counts=None, days_note='', threshold=None):
    # Explicit plot geometry keeps every global map at its original aspect and
    # reserves separate text lines so examples never overlap maps or colorbar.
    fig, axes = plt.subplots(1, 3, figsize=(22, 6.5))
    fig.subplots_adjust(left=.045, right=.935, bottom=.30, top=.82, wspace=.22)
    for i, (ax, values, label) in enumerate(zip(axes, arrays, LABELS)):
        stats = finite_summary(values, None if counts is None else counts[i])
        subtitle = f"{label}｜有效网格 {stats['valid_pixels']:,}（全网格{stats['grid_coverage_percent']:.1f}%）"
        if counts is not None:
            subtitle += f"\n有效日数中位数 {stats['valid_days_median']:.0f}天"
        image = add_map(ax, values, subtitle)
    color_ax = fig.add_axes([.95, .345, .011, .37])
    bar = fig.colorbar(image, cax=color_ax)
    bar.set_label('体积土壤湿度（m³/m³）', fontsize=11)
    fig.suptitle(title, fontsize=19, y=.96)
    examples, daily_info = [], None
    if threshold is not None:
        a, d = arrays[:2]
        common = np.isfinite(a) & np.isfinite(d)
        flagged, examples = select_difference_examples(a, d, threshold)
        number, total = int(flagged.sum()), int(common.sum())
        percent = 100*number/total if total else 0.
        rr, cc = np.where(flagged)
        axes[2].scatter(cc, rr, s=.75, c='#db0082', alpha=.65, linewidths=0, rasterized=True)
        for item in examples:
            row, col = item['row'], item['column']
            for ax in axes:
                ax.scatter([col], [row], s=110, facecolors='none', edgecolors='#d00075', linewidths=1.2)
                ax.annotate(str(item['number']), (col, row), xytext=(7, 8), textcoords='offset points',
                            fontsize=10, fontweight='bold', color='#970052',
                            bbox=dict(boxstyle='round,pad=.15', facecolor='white', edgecolor='none', alpha=.9))
        fig.text(.047, .245,
                 f'共同有效网格 {total:,}；|A−D| ≥ {threshold:g} m³/m³：{number:,}个，占共同有效区 {percent:.2f}% 。'
                 '合成图中的洋红点标出这些位置；差异提示需结合过境时刻理解。', fontsize=11)
        if examples:
            for i, item in enumerate(examples):
                fig.text(.047+i*.30, .19,
                         f"{item['number']}号（行{item['row']}，列{item['column']}）\n"
                         f"A={item['ascending']:.3f}，D={item['descending']:.3f}，A−D={item['a_minus_d']:+.3f}", fontsize=10)
        else:
            fig.text(.047, .19, '当日共同有效区中没有达到差异阈值的像元。', fontsize=10)
        differences = a[common]-d[common]
        daily_info = dict(common_valid_pixels=total, difference_threshold=threshold,
                          large_difference_pixels=number, large_difference_percent_of_common=percent,
                          paired_bias_a_minus_d=float(differences.mean()) if total else None,
                          paired_rmse=float(np.sqrt(np.mean(differences**2))) if total else None,
                          examples=examples)
    else:
        fig.text(.047, .225, '升轨、降轨分别按各自有效观测日平均；合成图先逐日合成，再对有效日等权平均。', fontsize=11)
        fig.text(.047, .175, '各轨有效日期可能不同，月均图之间的差异包含采样差异；有效日数保存在details/period_means_and_counts.npz。', fontsize=10)
    fig.text(.047, .095, days_note, fontsize=10)
    fig.text(.047, .045,
             '日合成：两轨都有效取(A＋D)/2，单轨有效保留该轨。浅灰=缺测；色标统一0—0.5，超过上限为饱和色。'
             '地图采用原生数组行列，不赋予未经确认的经纬坐标。', fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor='white')
    plt.close(fig)
    return daily_info


def seasonal_map(period, values, output):
    fig, ax = plt.subplots(figsize=(14, 7.8))
    fig.subplots_adjust(left=.07, right=.89, bottom=.20, top=.84)
    image = add_map(ax, values, '逐日两轨合成后，对该季节的有效日等权平均')
    color_ax = fig.add_axes([.91, .265, .015, .45])
    fig.colorbar(image, cax=color_ax, label='体积土壤湿度（m³/m³）')
    fig.suptitle(f'FY-3C VSM｜{period.label}\n{period.first} 至 {period.last}', fontsize=19, y=.96)
    stats = finite_summary(values, period.counts[2])
    expected = len(dates_between(period.first, period.last))
    fig.text(.07, .135,
             f"日历{expected}天，读到{len(period.dates_read)}个日文件；至少1天有效的网格 {stats['valid_pixels']:,}个，"
             f"这些网格的有效日数中位数 {stats['valid_days_median']:.0f}天。", fontsize=11)
    fig.text(.07, .09, '该图是有效观测平均；每个像元实际参与平均的日期和天数可能不同。浅灰=该季节没有有效观测。', fontsize=11)
    fig.text(.07, .045, '季节按北半球气象月份命名，南半球季节相反；采用原生数组行列。有效日数详见details中的NPZ。', fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor='white')
    plt.close(fig)


def period_plan(year, months):
    periods = []
    for month in months:
        first, last = month_bounds(year, month)
        periods.append(Period(f'month_{year}{month:02}', f'{year}年{month}月有效观测平均', first, last, True))
    for key, label, first, last in [
        ('DJF', '冬季 DJF', date(year-1, 12, 1), month_bounds(year, 2)[1]),
        ('MAM', '春季 MAM', date(year, 3, 1), date(year, 5, 31)),
        ('JJA', '夏季 JJA', date(year, 6, 1), date(year, 8, 31)),
        ('SON', '秋季 SON', date(year, 9, 1), date(year, 11, 30)),
    ]:
        periods.append(Period(f'season_{key}_{first:%Y%m%d}_{last:%Y%m%d}', f'{year}年{label}', first, last, False))
    return periods


def write_readme(output, summary):
    year = summary['year']
    daily = summary['daily']
    n_common = sum(item['common_valid_pixels'] for item in daily)
    n_large = sum(item['large_difference_pixels'] for item in daily)
    lines = [f'# FY-3C {year}年原始VSM探索图', '',
             f"- daily/：{len(daily)}张日图，{year}年{summary['daily_month']}月每天升轨、降轨、合成三面板。",
             f"- monthly/：{len(summary['monthly_periods'])}张月图，每月升轨、降轨、合成三面板。",
             '- seasonal/：4张季节合成均值图，分别独立保存。冬季为上年12月至当年2月；春3—5月、夏6—8月、秋9—11月。', '',
             '## 读取与合成规则', '',
             '分别从每个文件的VSM_A、VSM_D读取FillValue、valid_range、Slope、Intercept。先剔除填充值和原始有效范围外值，再按raw×Slope＋Intercept转换，单位cm³/cm³与m³/m³数值相同；零值属于有效范围，保留。',
             '日合成：两轨共同有效取(A＋D)/2；仅一轨有效保留该轨；两轨都无效保留缺测。这个规则与当前项目EH及邻域实验一致。HDF只提供升轨/降轨两个字段，没有官方合成字段和逐像元优先级或权重；算术平均是本项目采用的基线规则，尚非已核实的官方唯一要求。两次过境平均也不等于完整24小时平均。',
             '月、季升轨均值为升轨所有有效日的等权平均；降轨同理。合成均值先逐日合成，再对该像元有效日等权平均。因此每个日历日权重相同，不能直接用(升轨月均＋降轨月均)/2替代；也不同于将整月全部轨道观测混在一起平均。月均两轨有效日期可能不同，不能将月均差异全部解释为同日两轨差异。', '',
             '## 差异标注', '',
             f"只在同一天两轨共同有效的像元计算|A−D|，阈值为{summary['difference_threshold']:g} m³/m³。合成图的洋红点显示全部达标像元；编号圈出最多3个相隔至少90个原生网格单位的高差异示例（按差值绝对值降序选择），三面板同位置编号一致，下方写明行列、A、D及A−D。该阈值是探索提示，不是无效判据，合成值仍按原规则计算。",
             f"所选日图全月累计共同有效{n_common:,}个像元日，其中差异达阈值{n_large:,}个，占{100*n_large/n_common:.2f}%。这是按共同有效像元日加权的全月比例，不是独立空间像元比例。", '',
             '## 时间范围与缺文件', '',
             '季节名称按北半球气象月份约定；全球统一月份分组，南半球实际季节相反。冬季使用连续跨年时段，不把同年1、2、12月拼接。当前年度四季覆盖上年12月至当年11月，不能称为当年1—12月的四个自然季度。',
             '平均时只使用有效值，不将缺测当作零；有至少1天有效即显示，不额外套用陆地掩膜或观测天数阈值。低有效天数的均值代表性较弱，应结合对应counts解释。', '']
    for key, info in summary['periods'].items():
        missing = '、'.join(info['missing_dates']) or '无'
        count = info['statistics']['combined']
        lines.append(f"- {info['label']}（{info['first_date']}—{info['last_date']}）：读到{info['files_read']}/{info['calendar_days']}天；缺文件：{missing}；合成有效网格{count['valid_pixels']:,}，有效日数中位数{count['valid_days_median']:.0f}天。")
    lines += ['', '## 详细结果与复现', '',
              'details/period_means_and_counts.npz：每个周期保存<key>_mean、<key>_valid_days（形状3×y×x，顺序升轨/降轨/合成），以及<key>_both_valid_days（y×x，同日两轨都有效的天数）。计数0表示该周期没有相应观测，均值为NaN。mean为float64，valid_days和both_valid_days为uint16。',
              'details/summary.json：参数、输入元数据、逐日共同有效/差异统计、示例坐标、各周期缺文件及有效天数汇总。图只采用FY原生行列，保持原数组方向，不以四角经纬度线性插值伪造地理坐标。所有图统一色标0—0.5，数值超过上限时饱和显示，数据文件保留原值。', '',
              '```powershell',
              rf"& 'D:\Python\python.exe' scripts/exploration/plot_fy3c_vsm_overview.py --year {year} --daily-month {summary['daily_month']} --months {' '.join(map(str, summary['monthly_periods']))} --difference-threshold {summary['difference_threshold']:g}",
              '```', '']
    (output/'README.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, default=2019)
    parser.add_argument('--daily-month', type=int, default=7)
    parser.add_argument('--months', type=int, nargs='+', default=[1, 4, 7])
    parser.add_argument('--difference-threshold', type=float, default=.05)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 1 <= args.daily_month <= 12 or any(not 1 <= m <= 12 for m in args.months):
        parser.error('月份必须为1—12')
    if not np.isfinite(args.difference_threshold) or args.difference_threshold <= 0:
        parser.error('差异阈值必须为有限正数')
    if len(set(args.months)) != len(args.months):
        parser.error('--months中不能重复月份')
    output = (args.output or ROOT/f'archive/03_早期数据探索/fy3c_vsm_overview_{args.year}').resolve()
    for folder in ('daily', 'monthly', 'seasonal', 'details'):
        (output/folder).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False})
    periods = period_plan(args.year, args.months)
    first, last = month_bounds(args.year, args.daily_month)
    daily_dates = set(dates_between(first, last))
    requested = set(daily_dates)
    for period in periods:
        requested.update(dates_between(period.first, period.last))
    lookup = discover_files(args.data_root, {d.year for d in requested})
    # A continuous month is explicitly requested: fail instead of silently
    # producing fewer daily panels if a selected daily file is absent.
    absent = sorted(d.isoformat() for d in daily_dates if d not in lookup)
    if absent:
        raise FileNotFoundError(f'所选日图月份缺少文件，请换月或补齐：{absent}')
    summary = dict(year=args.year, daily_month=args.daily_month, monthly_periods=args.months,
                   difference_threshold=args.difference_threshold, output=str(output),
                   status='running', daily=[], periods={}, input_example=None,
                   aggregation='orbit-specific valid-day mean; composite is valid-day mean of daily orbit composites',
                   grid='native rows/columns; original row order; no assumed CRS',
                   color_scale=[0., .5], large_difference_is_quality_rejection=False)
    log(f'计划读取{len(requested)}个日历日；输出{len(daily_dates)}张日图、{len(args.months)}张月图、4张季节图')
    processed = 0
    for current in sorted(requested):
        path = lookup.get(current)
        if path is None:
            log(f'缺少原始文件：{current}，仅跳过该日的平均累积')
            continue
        arrays, metadata = read_day(path)
        if summary['input_example'] is None:
            summary['input_example'] = dict(path=str(path.resolve()), fields=metadata)
        for period in periods:
            if period.first <= current <= period.last:
                period.add(current, arrays)
        if current in daily_dates:
            filename = f'fy3c_vsm_{current:%Y%m%d}_ascending_descending_combined.png'
            daily_info = triptych(arrays, f'FY-3C VSM｜{current}｜原始日尺度观测', output/'daily'/filename,
                                  threshold=args.difference_threshold,
                                  days_note='标注点的行列从0起算；共同有效处差异可能包含日内变化和反演误差，需进一步核查。')
            daily_info.update(date=current.isoformat(), file=f'daily/{filename}',
                              statistics={name: finite_summary(values) for name, values in zip(TRACKS, arrays)})
            summary['daily'].append(daily_info)
            log(f'已输出日图 {current}；共同有效{daily_info["common_valid_pixels"]:,}，'
                f'差异达阈值占比{daily_info["large_difference_percent_of_common"]:.2f}%')
        processed += 1
        if processed % 60 == 0:
            log(f'已读取{processed}个日文件，正在累计月/季平均')
    archive = {}
    for period in periods:
        means = period.means()
        missing = [d.isoformat() for d in dates_between(period.first, period.last) if d not in lookup]
        if period.monthly:
            filename = f'fy3c_vsm_{period.first:%Y%m}_mean_ascending_descending_combined.png'
            relative = f'monthly/{filename}'
            triptych(means, f'FY-3C VSM｜{period.label}', output/relative, counts=period.counts,
                     days_note=f'{period.first} 至 {period.last}；读到{len(period.dates_read)}/'
                     f'{len(dates_between(period.first, period.last))}个日文件；缺文件：{",".join(missing) or "无"}。')
        else:
            filename = f'fy3c_vsm_{period.key}_combined_mean.png'
            relative = f'seasonal/{filename}'
            seasonal_map(period, means[2], output/relative)
        archive[period.key+'_mean'] = means
        archive[period.key+'_valid_days'] = period.counts
        archive[period.key+'_both_valid_days'] = period.both_days
        summary['periods'][period.key] = dict(label=period.label, first_date=period.first.isoformat(),
                                             last_date=period.last.isoformat(),
                                             calendar_days=len(dates_between(period.first, period.last)),
                                             files_read=len(period.dates_read), missing_dates=missing, file=relative,
                                             statistics={name: finite_summary(values, n) for name, values, n in zip(TRACKS, means, period.counts)})
        log(f'已输出{period.label}：{relative}')
    np.savez_compressed(output/'details/period_means_and_counts.npz', **archive)
    summary.update(status='complete', files_read=processed,
                   total_figures=len(summary['daily'])+len(periods))
    (output/'details/summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    write_readme(output, summary)
    log(f'完成：{summary["total_figures"]}张图；结果目录：{output}')


if __name__ == '__main__':
    main()
