"""Three core figures and a concise, evidence-limited annual EH report."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import h5py
import numpy as np

from fy3c_eh_data import log

METHODS=['Linear','Corrected ERA5','FY EH','FY+ERA5 EH']
LABELS=['线性插值','订正ERA5','仅FY EH','FY＋ERA5 EH']
COLORS=['#92989c','#d5a348','#387cb6','#d45245']
CASES=['random20','pixel14','patch9x9_7','whole_day']
CASE_LABELS=['随机遮挡20%','单像元连续14天','9×9空间块连续7天','每月整日遮挡1天']


def load_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def figures(output,summary,product):
    core=output/'core_results'
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for ax,case,label in zip(axes.ravel(),CASES,CASE_LABELS):
        rows=[next(r for r in summary['metrics'] if r['case']==case and r['method']==method) for method in METHODS]
        rmse=[r['common_rmse'] for r in rows]
        bars=ax.bar(np.arange(4),rmse,color=COLORS,width=.65)
        for bar,r in zip(bars,rows):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.001,
                    f"{r['common_rmse']:.4f}",ha='center',fontsize=10)
        ax.set_xticks(np.arange(4),LABELS,fontsize=10)
        ax.set_ylim(0,max(rmse)*1.26)
        ax.set_title(f"{label}｜共同评分点 {rows[0]['common_scored']:,}",fontsize=12)
        ax.set_ylabel('RMSE（m³/m³）'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
        ax.text(.02,.96,'各方法恢复率：'+' / '.join(f"{100*r['coverage']:.1f}%" for r in rows),
                transform=ax.transAxes,va='top',fontsize=8)
    fig.suptitle('2019年全年人工遮挡：四种方法在相同可评分位置比较',fontsize=16)
    fig.savefig(core/'01_全年四类缺失评价_2019.png',dpi=170); plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(12,8),layout='constrained',height_ratios=[2,1])
    for method,label,color in zip(METHODS,LABELS,COLORS):
        values=[]; coverage=[]
        for month in range(1,13):
            rows=[r for r in summary['monthly'] if r['method']==method and r['month']==month and r['case'] in CASES[:3]]
            values.append(np.mean([r['rmse'] for r in rows if r['rmse'] is not None]))
            coverage.append(100*np.mean([r['coverage'] for r in rows]))
        axes[0].plot(range(1,13),values,'o-',label=label,color=color)
        axes[1].plot(range(1,13),coverage,'o-',label=label,color=color)
    axes[0].set_ylabel('三类场景等权平均RMSE（m³/m³）')
    axes[0].set_title('按月份检查跨季节稳定性：随机、单像元14天、空间块7天')
    axes[0].legend(ncol=4); axes[1].set_ylabel('平均成功恢复率（%）'); axes[1].set_ylim(94,100.2)
    axes[1].set_xlabel('月份')
    for ax in axes: ax.set_xticks(range(1,13)); ax.grid(alpha=.2)
    fig.suptitle('2019年12个月均参与评价；此图使用各方法自身成功恢复位置',fontsize=14)
    fig.savefig(core/'02_逐月误差与恢复率_2019.png',dpi=170); plt.close(fig)

    # Historical run metadata retains the original absolute path.
    product_file = output / 'products' / Path(product['path']).name
    with h5py.File(product_file,'r') as nc:
        day=195  # July 15, fixed before inspecting reconstructed maps.
        fields=nc['vsm'][:,day].astype(float)
        source=nc['source_flag'][:,day]
        original=np.where(source[0]==1,fields[0],np.nan)
        domain=nc['reconstruction_domain'][:].astype(bool)
    fig,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
    arrays=[original,*fields,source[3].astype(float)]
    titles=['原始FY（日合成）',*LABELS,'FY＋ERA5 EH来源']
    for i,(ax,values,title) in enumerate(zip(axes.ravel(),arrays,titles)):
        if i==5:
            values=np.where(domain,values,np.nan)
            cmap=matplotlib.colors.ListedColormap(['#eeeeee','#172a3a','#e88930','#36a583','#9856b0'])
            im=ax.imshow(values,origin='upper',vmin=-.5,vmax=4.5,cmap=cmap,aspect='auto')
            bar=fig.colorbar(im,ax=ax,shrink=.65,ticks=[0,1,2,3,4])
            bar.ax.set_yticklabels(['未填补','原始观测','EH空间估计','时间回退','ERA5回退'])
        else:
            im=ax.imshow(values,origin='upper',vmin=0,vmax=.5,cmap='viridis',aspect='auto')
            bar=fig.colorbar(im,ax=ax,shrink=.65); bar.set_label('m³/m³')
        ax.set_title(title); ax.set_xlabel('FY原生网格列号'); ax.set_ylabel('行号（北侧在上）')
    fig.suptitle('2019-07-15真实缺口填补示例｜原观测保留，空白可能仍未填补\n'+
                 '2018可观测域内填补；临时EPSG:6933配准，非正式0.1°产品；颜色范围0—0.5仅用于显示',fontsize=14)
    fig.savefig(core/'03_真实缺口与来源_20190715.png',dpi=170); plt.close(fig)


def report(output):
    output=Path(output)
    summary=load_json(output/'details/evaluation_summary.json')
    product=load_json(output/'details/natural_product_summary.json')
    config=load_json(output/'config.json')
    calibration=load_json(output/'details/calibration.json')
    selected=load_json(output/'details/selected_parameters.json')
    figures(output,summary,product)
    rows=summary['metrics']
    lines=['# 2019全年EH填补实验：核心结果与解读','',
           '## 1. 实验范围与划分','',
           f"2018年356个FY日文件用于开发，2019年364个日文件用于探索性评价；两年都补齐365天日历，缺文件日保留原始缺失。2018缺9天，2019缺6月19日。ERA5两年均完整。FY共同有效时升降轨取均值，只有一轨有效则保留该轨。",
           f"2018至少一次FY有效的固定范围为{product['domain_pixels']:,}个原生网格，约25 km；不是独立陆地或反演适宜区掩膜。评价队列为2018至少20天有效、按24区域和观测量分层均衡抽取的{config['evaluation_pixels']:,}个像元，开发比较使用其中512个；未按2019数值筛选，不代表全球面积加权均值。",'',
           '## 2. 订正与EH参数','',
           f"ERA5在临时EPSG:6933网格下按相交面积聚合到FY，海岸像元要求至少50%单元面积存在有效ERA5。四角经纬度按中心解释、北侧在上；正式FY投影尚未确认，因此跨产品结果是初步实验。",
           f"从2018评价队列每像元每月最多抽两对共同有效观测，共{calibration['pairs']:,}对。按季度四折交叉验证比较不订正、均值偏移、Huber稳健线性回归（FY=a×ERA5+b），误差在最佳方案1%以内优先简单方法。24区域中方案计数："+
           '、'.join(f"{kind} {calibration['selected_types'].count(kind)}区" for kind in ['none','offset','huber'])+'；少于100对样本的区域使用全局拟合回退。区域系数见details/calibration_regions.csv，不能把无区域样本的全局回退误称为局地验证。',
           '开发EH时每个季度的订正系数只用其他三个季度拟合，并将该套系数应用于全年参考影像，防止通过时间回退间接使用该季度的拟合答案。2018季节场景用于选配置；最终订正用全2018重拟合，2019不再调参。',
           'EH采用参考影像目标值加邻居的目标－参考差值，权重同时考虑距离、参考影像相似性和整幅共同可见区差异标准差。只用原始可见像元作空间供体，不递归使用空间预测值；不照搬LST异常值剔除阈值。',
           f"仅FY配置：{selected['FY EH']}；FY＋ERA5配置：{selected['FY+ERA5 EH']}。空间窗口至少5个当天原始有效邻居；候选日期是固定偏移，不是窗口内每一天。",
           '空间阶段之后，对仍缺失位置从固定空间阶段序列取最近日期，等距取均值，最大距离31天；这一步允许空间预测作为时间供体，但不递归延伸时间供体。FY＋ERA5在仍无结果时使用订正ERA5回退并单独标记。线性对照要求前后两侧观测各在31天内；在年度观测序列两端（早于首次或晚于最后一次观测）用31天内最近值。订正ERA5直接填补没有局地残差模块。', '',
           '## 3. 全年人工遮挡评价','',
           'random20：全球原有效像元日随机隐藏20%；pixel14：每个像元每月隐藏一个14天日历段；patch9x9_7：每个固定9×9块每月隐藏同一个7天日历段（相邻块的起始日不同）；whole_day：每月15日整幅FY隐藏。自然缺失始终保留，所有方法共用遮挡；被隐藏值从所有FY参考日期中移除。评分只在队列中原本有效且被隐藏的位置，365天、12个月均覆盖。',
           '表中RMSE使用四种方法均有预测的共同评分点，单位m³/m³；恢复率的分母是该场景全部人为隐藏的原有效评分点。主评价不截断预测值。', '',
           '|场景|共同评分点|线性RMSE|订正ERA5 RMSE|仅FY EH RMSE|FY＋ERA5 EH RMSE|联合EH相对线性变化|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for case,label in zip(CASES,CASE_LABELS):
        case_rows=[next(r for r in rows if r['case']==case and r['method']==method) for method in METHODS]
        rmse=[r['common_rmse'] for r in case_rows]
        change=(rmse[3]/rmse[0]-1)*100
        lines.append(f"|{label}|{case_rows[0]['common_scored']:,}|"+'|'.join(f'{v:.5f}' for v in rmse)+f'|{change:+.1f}%|')
    lines+=['','### 如何解释','']
    for case,label in zip(CASES,CASE_LABELS):
        r=[next(r for r in rows if r['case']==case and r['method']==method) for method in METHODS]
        best=min(range(4),key=lambda i:r[i]['common_rmse'])
        lines.append(f"- {label}：共同评分点上{LABELS[best]}误差最低。仅FY EH相对线性RMSE变化{(r[2]['common_rmse']/r[0]['common_rmse']-1)*100:+.1f}%，FY＋ERA5 EH相对仅FY EH变化{(r[3]['common_rmse']/r[2]['common_rmse']-1)*100:+.1f}%；负值表示改善。联合EH恢复率为{r[3]['coverage']*100:.2f}%。")
    lines+=['','这些比较区分了两个问题：仅FY EH是否从邻域变化转移中获益，以及ERA5加入后是否提供超出简单背景填补的增益。联合EH与订正ERA5直接对照的差异才体现局地FY残差及FY时空参考的作用；直接背景较差不意味着联合方式一定较差。',
            '本轮仅FY EH在四类场景均低于线性插值，其中整日缺失只有小幅改善；整幅目标没有当天FY供体时，空间步骤无法直接完成估计，依赖前后日期的空间阶段结果回退。FY＋ERA5 EH在四场景均高于仅FY EH，说明当前简单区域订正和参考加权方式尚未把ERA5信息转化为精度收益。',
            'ERA5直接填补RMSE约0.11，区域订正后仍存在较大逐像元偏差；将其作为参考可能通过错误空间梯度引入误差。这是候选解释，尚未通过配准敏感性、分区残差和参考权重消融区分产品代表性差异、网格误差、区域拟合粗糙和权重设计的作用，不能把退化归咎于ERA5数据本身。',
            'details/paired_pixel_bootstrap_2019.csv按像元整组重采样400次，给联合EH与对照的成对RMSE差95%区间。未按更大空间块重采样，未覆盖参数和地理配准不确定性，不能当成全球独立样本置信区间。', '',
            '## 4. 真实缺口与年度文件','',
            '|方法|待填补像元日|成功填补|填补比例|EH空间|时间回退|ERA5回退|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for method,label in zip(METHODS,LABELS):
        st=product['methods'][method]
        lines.append(f"|{label}|{st['domain_missing']:,}|{st['filled']:,}|{100*st['fill_fraction']:.2f}%|{st['eh_spatial']:,}|{st['temporal_nearest']:,}|{st['era_direct']:,}|")
    lines+=['', '年度NetCDF：`../products/FY3C_EH_comparison_2019_daily_provisional.nc`，维度method×time×y×x（4×365×586×1383），含vsm、source_flag、quality_flag、time、x/y、latitude/longitude、crs、reconstruction_domain及原文件缺失日期标记。NaN仍表示未解决；不提供未经校准的不确定性。',
            'source_flag：0未填补，1原始FY，2 EH空间估计，3最近日期回退，4订正ERA5直接/回退，5线性插值，6观测序列端点最近值。quality_flag是位标记：1域外、2原日文件缺失、4重建值、8物理范围截断、16临时地理配准（全域设置）。',
            '全部原始有效FY值逐项保持一致，域外原始观测也保留。真实缺口预测仅按HDF物理有效范围[0,1]处理越界，未按FY样本最大值0.5截断；各方法截断数见details/natural_product_summary.json。填补比例衡量覆盖能力，不是准确率。',
            '人工遮挡恢复率接近100%，但仅FY在全部自然缺口仅填补约79%，原因是评分点原本有观测、且队列要求2018至少20天有效；真实缺口还包含长期或季节性无观测和极稀疏区域。人为遮挡的成功率不能外推为真实缺口全部已解决。仅FY填补中超过一半来自时间回退，需关注长缺口平坦化和不可靠季节。联合方案覆盖更高，也不能据此判断真实缺失更准确。', '',
            '## 5. 三张图与下一步','',
            '1. 01：四类缺失的RMSE柱状图；柱越低越好。上方列出恢复率，避免只看成功位置的误差。',
            '2. 02：12个月三类场景等权平均RMSE和恢复率，检查全年汇总是否掩盖某些月份退化。各方法自身可评分位置可能不同，严格配对比较以01和04表共同评分列为准。',
            '3. 03：预先固定的2019-07-15原始图、四方法及联合EH来源图；用于观察空间填补范围和回退依赖，不能据连续画面断言精度提高。',
            '先核实正式FY网格和物理适宜区，再在相同遮挡协议下加入空间块留出、跨年检验和站点验证；针对区域偏差大的ERA5背景，可用2018检验更细分区或残差订正，不能根据2019结果继续调参后仍称其独立测试。当前2019已经多轮探索，不是新盲测年份。',
            '本轮覆盖全球原生数组的全部365天，但只在2018可观测域内尝试填补；尚不是全球所有陆地无缝产品，也不是0.1°降尺度成果。仅使用当年数据，年初年末上下文不对称；EH原生数组邻域尚不跨经度接缝搜索。未来日期参与参考，属于离线重建；实时预警需另做仅历史信息实验。', '']
    (output/'core_results/README.md').write_text('\n'.join(lines),encoding='utf-8')
    log('Core report ready: three figures, one metrics table, README.')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    report(parser.parse_args().output)
