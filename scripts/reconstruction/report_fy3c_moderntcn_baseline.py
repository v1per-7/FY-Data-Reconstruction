"""Compact paired ModernTCN / SAITS / linear report; never trains models."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_fy3c_saits_comparison import SCENARIOS, SEEDS, write_json
from run_fy3c_saits_pilot import write_csv


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))


def mean_sd(x):
    x=np.asarray(x,float)
    return float(np.mean(x)),float(np.std(x,ddof=1)) if len(x)>1 else 0.


def paired_pixel_bootstrap(modern, comparator, truth, pixels):
    """RMSE difference CI, pixels as clusters; training seeds are averaged first."""
    ids, inverse=np.unique(pixels,return_inverse=True)
    n=np.bincount(inverse)
    se_m=np.stack([np.bincount(inverse,weights=(p-truth)**2) for p in modern])
    se_c=np.stack([np.bincount(inverse,weights=(p-truth)**2) for p in comparator])
    def change(weights):
        den=weights@n
        return np.mean(np.sqrt((se_m@weights)/den)-np.sqrt((se_c@weights)/den))
    rng=np.random.default_rng(20261109)
    estimates=[]
    for _ in range(1000):
        weights=np.bincount(rng.integers(0,len(ids),len(ids)),minlength=len(ids))
        estimates.append(change(weights))
    point=change(np.ones(len(ids)))
    lower,upper=np.quantile(estimates,[.025,.975])
    return dict(rmse_difference=float(point),ci95_lower=float(lower),ci95_upper=float(upper),
                pixel_clusters=len(ids),bootstrap_repeats=1000,
                note="pixel-cluster CI conditional on three fixed training seeds; negative favors ModernTCN")


def generate_report(output, reference):
    output,reference=Path(output),Path(reference)
    results=output/"core_results";results.mkdir(exist_ok=True)
    details=output/"details"
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    summary,intervals,groups=[],[],[]
    modern_prediction={};saits_prediction={}
    for window,scheme in [(31,'A'),(61,'C')]:
        modern_rows=[];saits_rows=[]
        for seed in SEEDS:
            md=details/f"moderntcn_{window}d_random_seed{seed}"
            sd=reference/f"{scheme}_{window}d_random_seed{seed}"
            modern_rows.extend(read_csv(md/'test_metrics.csv'))
            saits_rows.extend(read_csv(sd/'test_metrics.csv'))
            with np.load(md/'test_predictions.npz') as f:modern_prediction[window,seed]={k:f[k] for k in f.files}
            with np.load(sd/'test_predictions.npz') as f:saits_prediction[window,seed]={k:f[k] for k in f.files}
        for group in ['all','low','medium','high']:
            for scenario in SCENARIOS:
                for method,rows in [('ModernTCN',modern_rows),('SAITS',saits_rows),('linear_interpolation',modern_rows)]:
                    rs=[r for r in rows if r['group']==group and r['scenario']==scenario and r['method']==method]
                    assert len(rs)==3
                    row=dict(window_days=window,scenario=scenario,method=method,group=group,n=int(rs[0]['n']))
                    assert len({r['n'] for r in rs})==1
                    for key in ['mae','rmse','bias','pearson','out_of_physical_range_pct','prediction_coverage']:
                        row[key+'_mean'],row[key+'_sd']=mean_sd([float(r[key]) for r in rs])
                    groups.append(row)
                    if group=='all':summary.append(row)
        for scenario in SCENARIOS:
            m=[modern_prediction[window,s][scenario+'_moderntcn'] for s in SEEDS]
            a=[saits_prediction[window,s][scenario+'_saits'] for s in SEEDS]
            l=[modern_prediction[window,s][scenario+'_linear'] for s in SEEDS]
            truth=modern_prediction[window,SEEDS[0]][scenario+'_truth']
            pixels=modern_prediction[window,SEEDS[0]][scenario+'_pixel']
            for against,c in [('SAITS',a),('linear_interpolation',l)]:
                intervals.append(dict(window_days=window,scenario=scenario,against=against,
                                      **paired_pixel_bootstrap(m,c,truth,pixels)))
    # One user-facing table; detailed group/interval diagnostics remain under details.
    compact=[]
    for r in summary:
        compact.append({k:r[k] for k in ['window_days','scenario','method','n','mae_mean','mae_sd','rmse_mean','rmse_sd','bias_mean','pearson_mean']})
    write_csv(results/'04_fy3c_moderntcn_test_metrics_2019.csv',compact)
    write_csv(details/'test_metrics_by_observation_group.csv',groups)
    write_csv(details/'paired_pixel_bootstrap.csv',intervals)

    def metric(window,scenario,method,key):
        return next(r[key] for r in summary if r['window_days']==window and r['scenario']==scenario and r['method']==method)

    labels=['随机20%','1天缺口','3天缺口','7天缺口','14天缺口']
    colors={'linear_interpolation':'#7E8790','SAITS':'#3C83B5','ModernTCN':'#D37939'}
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),constrained_layout=True,sharey=True)
    for ax,window in zip(axes,[31,61]):
        for i,method in enumerate(colors):
            x=np.arange(5)+(i-1)*.24
            ax.bar(x,[metric(window,s,method,'rmse_mean') for s in SCENARIOS],width=.23,
                   yerr=[metric(window,s,method,'rmse_sd') for s in SCENARIOS],capsize=2,
                   label='线性插值' if method=='linear_interpolation' else method,color=colors[method])
        ax.set_xticks(range(5),labels);ax.set_title(f'{window}天输入窗口  相同31天核心评价区间')
        ax.set_ylabel('RMSE（cm³/cm³）');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.legend(fontsize=9)
    fig.suptitle('2019年人工遮挡恢复  柱高为3个种子均值  误差线为种子间标准差')
    fig.savefig(results/'01_fy3c_moderntcn_error_comparison_2019.png',dpi=170);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,3.8),constrained_layout=True,sharey=True)
    training=[]
    for ax,window in zip(axes,[31,61]):
        for seed in SEEDS:
            d=details/f'moderntcn_{window}d_random_seed{seed}'
            history=read_csv(d/'epoch_metrics.csv');done=json.loads((d/'completed.json').read_text())
            x=[int(r['epoch']) for r in history];y=[float(r['val_mae_cm3_cm3']) for r in history]
            line=ax.plot(x,y,marker='.',label=f'种子{str(seed)[-2:]}')[0]
            e=done['best_epoch'];ax.scatter(e,y[e-1],marker='*',s=110,color=line.get_color(),zorder=4)
            training.append(dict(window=window,seed=seed,**done))
        ax.set(title=f'{window}天窗口  星号为选用轮次',xlabel='训练轮次',ylabel='2018验证MAE（cm³/cm³）')
        ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.savefig(results/'02_fy3c_moderntcn_validation_curves_2018.png',dpi=170);plt.close(fig)
    write_json(details/'training_summary.json',training)

    decision=json.loads((output/'selection_frozen_before_test.json').read_text())
    selected=decision['selected_window']
    first=modern_prediction[selected,SEEDS[0]]
    truth=first['example_truth'];mask=first['example_mask']
    examples=np.flatnonzero((mask.sum((1,2))>=2) & (np.isfinite(truth).sum((1,2))-mask.sum((1,2))>=2))[:2]
    fig,axes=plt.subplots(2,1,figsize=(11,6),constrained_layout=True,squeeze=False)
    with np.load(reference/'prepared_data.npz') as data:
        for ax,i in zip(axes[:,0],examples):
            date=data['dates'][first['example_start'][i]+np.arange(31)].astype('datetime64[D]')
            y=truth[i,:,0];h=mask[i,:,0];visible=np.isfinite(y)&~h
            ax.plot(date,y,color='#B0B0B0',lw=.8,alpha=.6)
            ax.scatter(date[visible],y[visible],s=14,c='#333333',label='可见FY观测',zorder=5)
            ax.scatter(date[h],y[h],marker='x',s=40,c='black',label='遮挡前FY值（评价参考）',zorder=6)
            mp=np.mean([modern_prediction[selected,s]['example_prediction'][i,:,0] for s in SEEDS],axis=0)
            sp=np.mean([saits_prediction[selected,s]['example_prediction'][i,:,0] for s in SEEDS],axis=0)
            for name,v in [('linear_interpolation',first['example_linear'][i,:,0]),('SAITS',sp),('ModernTCN',mp)]:
                ax.scatter(date[h],v[h],s=27,marker='o',color=colors[name],label='线性插值' if name=='linear_interpolation' else name)
            coord=data['coords'][first['example_pixel'][i]]
            ax.set_title(f'{selected}天输入  7天人为缺口  row={coord[0]}, col={coord[1]}  固定顺序样本{i}')
            ax.set_ylabel('VSM（cm³/cm³）');ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=3)
    fig.savefig(results/'03_fy3c_moderntcn_gap_examples_2019.png',dpi=170);plt.close(fig)

    config=json.loads((output/'suite_config.json').read_text())
    lines=['# ModernTCN纯时间基线结果说明','',
           '## 试验方案','',
           '- 使用固定4096个像元、2014—2017训练8000个窗口、2018验证2000个、2019测试2000个。每个样本仅含同一像元VSM，不输入邻域、ERA5或FY3D。',
           '- 31/61天输入各3个种子；61天是在同一31天核心前后各扩展15天，禁止跨年借用数据，边界以缺失填充。仅评价相同核心日期、相同原始有效值。',
           '- 动态随机遮挡核心有效值的20%；Adam 0.001，batch64，最多20轮，验证随机遮挡MAE连续5轮不改善则停止。',
           '- ModernTCN采用官方人工遮挡MSE；SAITS历史结果采用MAE形式的ORT+MIT。归一化、样本和评价位置一致，但损失和网络容量不同，所以是方法基线比较，不是完全控制训练因素的结构消融。',
           '- 同长度线性插值使用相同可见数据；两端缺口沿用最近端点值。2019已在先前试验查看，本次是探索性比较。',
           '', '## 主要结果','',
           f"- 仅按2018五种场景MAE等权均值、跨三种子平均，选定{selected}天窗口；在本轮计算2019预测前已冻结选择。",'']
    for window in [31,61]:
        lines.extend([f'### {window}天窗口','', '| 测试场景 | 线性RMSE | SAITS RMSE | ModernTCN RMSE | ModernTCN相对线性变化 | 相对SAITS变化 |',
                      '|---|---:|---:|---:|---:|---:|'])
        for scenario,label in zip(SCENARIOS,labels):
            l=metric(window,scenario,'linear_interpolation','rmse_mean');a=metric(window,scenario,'SAITS','rmse_mean');m=metric(window,scenario,'ModernTCN','rmse_mean')
            lines.append(f'|{label}|{l:.5f}|{a:.5f}|{m:.5f}|{(m/l-1)*100:+.1f}%|{(m/a-1)*100:+.1f}%|')
        lines.append('')
    nbetter=sum(metric(w,s,'ModernTCN','rmse_mean')<metric(w,s,'linear_interpolation','rmse_mean') for w in [31,61] for s in SCENARIOS)
    abetter=sum(metric(w,s,'ModernTCN','rmse_mean')<metric(w,s,'SAITS','rmse_mean') for w in [31,61] for s in SCENARIOS)
    lines.extend([f'- 在2种窗口×5种场景共10项比较中，ModernTCN有{nbetter}项RMSE低于同长度线性插值，{abetter}项低于同长度SAITS。不能只凭个别示例判定普遍优势。',
                  '- details/paired_pixel_bootstrap.csv给出按像元聚类、1000次重采样的RMSE差值区间；负值有利于ModernTCN，区间跨0时证据不足。区间条件于当前3个种子和像元群体，不覆盖全部训练不确定性。','',
                  '## 三张图和一张表怎么看','',
                  '1. 01误差比较图：左右分别为31/61天；每种场景三根柱对应同样评价点。越低越好，误差线只表示3次训练的波动，不是观测误差区间。',
                  '2. 02验证曲线：只来自2018年。星号为最终检查点；后续上升表示泛化退化，末轮仍改善表示当前训练预算下可能尚未充分收敛。',
                  '3. 03缺口示例：使用验证集选出的窗口，固定样本顺序前两项，不按效果挑选。黑叉为被隐藏的原FY值，彩点为各方法恢复结果；自然缺失无真值，图中不据此评价精度。模型点为3种子预测均值，主指标仍按种子分别计算再平均。',
                  '4. 04指标表：30行=2窗口×5场景×3方法。n是评价观测点数，MAE/RMSE/Bias单位为cm³/cm³，Bias为估计减FY参考，Pearson是所有被遮挡评价点的总体相关，不是逐像元时间相关。均值和标准差在3种子间统计，线性插值没有训练波动。','',
                  '## 收敛与资源',''])
    for t in training:
        at_limit=t['epochs']==config['epochs'] and t['best_epoch']==t['epochs']
        lines.append(f"- {t['window']}天 种子{t['seed']}：运行{t['epochs']}轮，最佳第{t['best_epoch']}轮，GPU分配峰值{t['gpu_peak_allocated_mib']:.0f}MiB。"+('最佳仍在末轮，不能声称充分收敛。' if at_limit else '使用最佳验证轮次。'))
    lines.extend(['','## 解释边界与后续','',
                  '人工遮挡评价衡量对已有FY有效观测的恢复一致性，并非地面真值精度。短缺口可能已被插值很好描述；更换时间骨干也不会自动增加新的观测约束。空间成片缺失、从未观测像元、0.1°细节以及2020年以后长期外推均未在本试验验证。',
                  '接下来应先量化目标缺失时邻域是否仍有有效值，再比较单像元与同产品邻域输入。随机缺失、连续缺口和空间成片缺失分开评价，同时保留简单空间插值。若确认训练仍在持续改善，可在相同验证规则下补充收敛试验；不能根据2019测试结果反复调参。'])
    (results/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (output/'README.md').write_text('# ModernTCN纯时间基线\n\n主要结果：[core_results/README.md](core_results/README.md)。日常只需查看3张图、1张表。\n\n'+
         'details/ 保存6次训练、模型、验证/测试预测和配对核查；suite.log、suite_status.json、gpu_status.json、gpu_telemetry.csv用于实时监控。\n',encoding='utf-8')
    print(f'Report generated: {results}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--reference',type=Path,required=True)
    a=p.parse_args();generate_report(a.output,a.reference)
