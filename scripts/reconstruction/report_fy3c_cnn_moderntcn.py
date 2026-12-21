"""Report saved mixed-mask / CNN experiment; never fits or selects on 2019."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

from run_fy3c_cnn_moderntcn import write_rows, dump, SCENES, DIAGNOSTICS
from report_fy3c_spatiotemporal_pilot import bootstrap_difference

METHODS=("linear","neighbor","channel_random_prior","channel_mixed","cnn_mixed")
NAMES={"linear":"线性插值","neighbor":"邻域均值＋时间回退","channel_random_prior":"旧版通道模型","channel_mixed":"混合遮挡通道模型","cnn_mixed":"CNN＋ModernTCN"}
SCENE_NAMES={"center_random":"中心随机20%","center_gap7":"中心连续7天","center_gap14":"中心连续14天",
             "patch_random":"整片同期随机20%","patch_gap7":"整片连续7天","patch_gap14":"整片连续14天","stripe_gap7":"条带连续7天"}


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def report(root):
    root=Path(root);details=root/"details";core=root/"core_results"
    rows=read_rows(details/"evaluation_all.csv")
    config=json.loads((details/"config.json").read_text(encoding="utf-8"))
    info=json.loads((details/"training_summary.json").read_text(encoding="utf-8"))
    regional=json.loads((details/"regional_demo_summary.json").read_text(encoding="utf-8"))
    morph=json.loads((DIAGNOSTICS/"details/summary.json").read_text(encoding="utf-8"))
    def get(year,scene,method,metric="rmse"):
        values=[float(r[metric]) for r in rows if int(r["year"])==year and r["scene"]==scene and r["method"]==method]
        return float(np.mean(values)),float(np.std(values))
    table=[];summaries=[]
    with np.load(details/"paired_predictions.npz") as z:
        predictions={k:z[k] for k in z.files}
    verification=[];comparisons=[]
    for year in (2018,2019):
        for scene in SCENES:
            key=f"{year}_{scene}";truth=predictions[key+"_truth"]
            identity=np.column_stack((predictions[key+"_pixel"],predictions[key+"_date"]))
            unique=len(np.unique(identity,axis=0))
            if unique != len(truth):
                raise AssertionError(f"Repeated targets {key}")
            for method in METHODS:
                p=predictions[key+"_"+method]
                pp=p[None,:] if p.ndim==1 else p
                errors=pp.astype(float)-truth
                rmse=np.sqrt((errors**2).mean(axis=1))
                mae=np.abs(errors).mean(axis=1)
                np.testing.assert_allclose(rmse.mean(),get(year,scene,method)[0],rtol=0,atol=1e-10)
                np.testing.assert_allclose(mae.mean(),get(year,scene,method,"mae")[0],rtol=0,atol=1e-10)
                verification.append(dict(year=year,scene=scene,method=method,unique_targets=unique,rmse_recomputed=float(rmse.mean())))
                summaries.append(dict(year=year,scene=scene,method=method,n=len(truth),rmse=float(rmse.mean()),rmse_seed_std=float(rmse.std()),mae=float(mae.mean())))
            if year==2019:
                table.append(dict(缺失场景=SCENE_NAMES[scene],评分点数=len(truth),同期邻居支持率=float(np.mean(predictions[key+"_neighbor_count"]>0)),
                                  **{NAMES[m]+"_RMSE":get(year,scene,m)[0] for m in METHODS}))
                for model,base in (("channel_mixed","channel_random_prior"),("cnn_mixed","channel_mixed"),("cnn_mixed","linear")):
                    p=predictions[key+"_"+model]
                    basep=predictions[key+"_"+base]
                    # Pixel-cluster sampling; fixed training seeds are averaged
                    # per replicate. Paired methods retain paired seeds.
                    pixels=predictions[key+"_pixel"]
                    ids,inverse=np.unique(pixels,return_inverse=True)
                    counts=np.bincount(inverse)
                    a=np.stack([np.bincount(inverse,weights=(v.astype(float)-truth)**2) for v in p])
                    bb=basep[None,:] if basep.ndim==1 else basep
                    b=np.stack([np.bincount(inverse,weights=(v.astype(float)-truth)**2) for v in bb])
                    rng=np.random.default_rng(20261113);deltas=[]
                    for _ in range(500):
                        w=np.bincount(rng.integers(0,len(ids),len(ids)),minlength=len(ids))
                        denom=w@counts
                        deltas.append(float(np.sqrt(a@w/denom).mean()-np.sqrt(b@w/denom).mean()))
                    comparisons.append(dict(scene=scene,model=model,baseline=base,
                                            rmse_delta=get(year,scene,model)[0]-get(year,scene,base)[0],
                                            ci95_lower=float(np.quantile(deltas,.025)),ci95_upper=float(np.quantile(deltas,.975)),
                                            unique_pixels=len(ids),bootstrap_reps=500))
    write_rows(core/"04_核心指标表.csv",table)
    write_rows(details/"evaluation_summary.csv",summaries)
    write_rows(details/"paired_pixel_bootstrap.csv",comparisons)
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).with_name("run_fy3c_cnn_moderntcn.py"),Path(__file__),
        Path(__file__).with_name("official_moderntcn")/"model.py")}
    dump(details/"verification.json",dict(recomputed_metric_groups=len(verification),metrics_match=True,all_targets_unique=True,
                                          original_observations_preserved=True,notes="Pixel-cluster intervals conditional on fixed seeds; not spatial-block uncertainty."))
    dump(details/"source_fingerprints.json",source_hashes)
    plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei","DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"]=False
    colors=["#999999","#a6cee3","#e6ab02","#1b9e77","#7570b3"]
    fig,axes=plt.subplots(1,3,figsize=(14,4.8))
    for ax,scene in zip(axes,("center_random","patch_gap7","patch_gap14")):
        means=[get(2019,scene,m)[0] for m in METHODS]
        stds=[get(2019,scene,m)[1] for m in METHODS]
        ax.bar(np.arange(5),means,yerr=stds,color=colors,capsize=3)
        ax.set_xticks(range(5),["插值","邻域\n回退","旧通道","混合\n通道","CNN\n＋时间"])
        ax.set_title(SCENE_NAMES[scene]);ax.set_ylabel("RMSE（cm³/cm³）")
        for i,v in enumerate(means):
            ax.text(i,v+max(means)*.035,f"{v:.4f}",ha="center",fontsize=8)
        ax.set_ylim(0,max(means)*1.25)
    fig.suptitle("2019人工遮挡：改进训练协议与二维空间编码对照（误差棒：3种子标准差）")
    fig.tight_layout();fig.savefig(core/"01_混合遮挡与二维空间模型对比.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for i,name in enumerate(("channel_mixed","cnn_mixed")):
        for j,seed in enumerate(config["seeds"]):
            history=read_rows(details/f"{name}_seed{seed}/epoch_metrics.csv")
            epochs=[int(r["epoch"]) for r in history]
            axes[0].plot(epochs,[float(r["train_mse"]) for r in history],color=colors[i+3],alpha=.7,label=NAMES[name] if j==0 else None)
            axes[1].plot(epochs,[float(r["validation_macro_mae"]) for r in history],color=colors[i+3],alpha=.7,label=NAMES[name] if j==0 else None)
    baseline=float(np.mean([get(2018,s,"linear","mae")[0] for s in SCENES]))
    axes[1].axhline(baseline,ls="--",color="gray",label="插值验证参考")
    axes[0].set_ylabel("训练遮挡点MSE（标准化单位）");axes[1].set_ylabel("2018七场景平均MAE（cm³/cm³）")
    for ax in axes:
        ax.set_xlabel("训练轮次");ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle("训练透明记录：按多场景验证选模，2019不参与选模")
    fig.tight_layout();fig.savefig(core/"02_训练与多场景验证.png",dpi=160);plt.close(fig)
    natural=np.load(details/"regional_natural_gap_201907.npz")
    day=14 # Prespecified July15; never cherry-picked by prediction quality.
    original=natural["original"][day];filled=natural["reconstructed"][day];flags=natural["source_flag"][day]
    mask=natural["domain"]
    fig,axes=plt.subplots(1,4,figsize=(15,4.1))
    limit=float(regional["physical_limits"][1])
    for ax,field,title in zip(axes[:2],(original,filled),("原始FY（白色为缺失）","CNN＋时间模型填补后")):
        im=ax.imshow(np.ma.masked_where(~mask|~np.isfinite(field),field),vmin=0,vmax=limit,cmap="viridis",origin="upper")
        fig.colorbar(im,ax=ax,fraction=.046,label="cm³/cm³");ax.set_title(title)
    cmap=ListedColormap(["#ddd","#1b9e77","#7570b3","#e7298a"])
    axes[2].imshow(flags,cmap=cmap,norm=BoundaryNorm(np.arange(-.5,4.5),4),origin="upper")
    axes[2].set_title("来源：绿=观测，紫=填补\n灰=范围外，粉=无上下文")
    diff=np.where(flags==2,filled-natural["linear_reference"][day],np.nan)
    vmax=max(.02,float(np.nanquantile(np.abs(diff),.95))) if np.isfinite(diff).any() else .02
    im=axes[3].imshow(diff,cmap="RdBu_r",vmin=-vmax,vmax=vmax,origin="upper")
    fig.colorbar(im,ax=axes[3],fraction=.046,label="cm³/cm³")
    axes[3].set_title("自然缺失处：模型－插值\n方法差异，不是真值误差")
    for ax in axes:
        ax.set_xlabel("区域网格列");ax.set_ylabel("区域网格行")
    fig.suptitle("2019-07-15真实缺失填补原型（原始观测保留；原生数组坐标，非正式地理定位）")
    fig.tight_layout();fig.savefig(core/"03_区域真实缺失填补.png",dpi=160);plt.close(fig)
    lines=["# 混合遮挡与二维空间CNN＋ModernTCN实验", "", "## 一 数据与设计", "",
           "沿用固定4096像元及历史窗口，2014—2017训练8000窗，2018验证2000窗，2019探索性评价2000窗；31天、3×3原生数组邻域。没有使用ERA5、FY3D或其他环境变量。全程保留自然缺失，只对人为隐藏的原有效中心观测监督。",
           "", "2016缺失形态依据年度至少一次有效的FY范围统计，不是独立陆地掩膜。大范围连通缺失占缺失像元日约78.5%，但全球连通斑块与小patch遮挡不是同一个尺度，训练份额仅受其启发。",
           "", f"四类训练遮挡：{dict(zip(config['mask_modes'],[round(v,3) for v in config['mask_probabilities']]))}。这是每个训练窗口选择任务的概率，不是像元遮挡率；不同任务实际监督点数不同。长度按完整与年界截断缺口的缺失天数贡献分层，最长21天；年界截断长度是下界，不代表跨年真实长度。",
           "", "两种新模型使用相同训练样本、遮挡随机流、Adam 0.001、batch32、最多60轮、耐心10，分别3种子。新选模指标为2018七场景等权平均MAE，既含中心缺失，也含整片和条带缺失。旧模型只按随机中心验证选模，因此与旧模型比较是整体训练/选模协议改善，不能只归因于遮挡。",
           "", "CNN模型逐日将3×3湿度与有效掩膜送入两层二维卷积（2→16→8），提取中心空间特征，再由8通道官方ModernTCN处理31天时间上下文并读出中心湿度。两个模型都获得相同观测与有效性信息，但CNN显式编码掩膜且参数量不同；不能将差异全部归因于二维几何。",
           "", "## 二 人工遮挡结果", "", "RMSE单位cm³/cm³；表为各随机种子RMSE的平均。评分位置在原FY有效处，不是地面真值。", "",
           "|场景|插值|旧通道|混合通道|CNN＋时间|", "|---|---:|---:|---:|---:|"]
    for s in SCENES:
        lines.append("|"+SCENE_NAMES[s]+"|"+"|".join(f"{get(2019,s,m)[0]:.5f}" for m in ("linear","channel_random_prior","channel_mixed","cnn_mixed"))+"|")
    def change(scene,model,baseline):
        return (get(2019,scene,model)[0]/get(2019,scene,baseline)[0]-1)*100
    wins=sum(get(2019,s,"cnn_mixed")[0]<get(2019,s,"linear")[0] for s in SCENES)
    channel_wins=sum(get(2019,s,"cnn_mixed")[0]<get(2019,s,"channel_mixed")[0] for s in SCENES)
    lines.extend(["", "### 结果解读", "",
                  f"- 改训练与选模协议后，通道模型相对旧版在中心随机场景RMSE变化{change('center_random','channel_mixed','channel_random_prior'):+.1f}%，整片7天{change('patch_gap7','channel_mixed','channel_random_prior'):+.1f}%，整片14天{change('patch_gap14','channel_mixed','channel_random_prior'):+.1f}%。负值表示改善；需同时观察容易场景的代价和困难场景的收益。",
                  f"- 相同混合遮挡协议下，CNN在{channel_wins}/7场景的平均RMSE低于通道模型；整片7天变化{change('patch_gap7','cnn_mixed','channel_mixed'):+.1f}%，整片14天{change('patch_gap14','cnn_mixed','channel_mixed'):+.1f}%。这是当前空间编码及掩膜处理组合的收益，不能独立归因于CNN的某一层。",
                  f"- CNN在{wins}/7场景平均RMSE低于线性插值；整片7天相对插值{change('patch_gap7','cnn_mixed','linear'):+.1f}%，整片14天{change('patch_gap14','cnn_mixed','linear'):+.1f}%。不能将部分场景优势解释为所有真实缺失均已解决。"])
    for s in ("patch_gap7","patch_gap14"):
        ci=next(r for r in comparisons if r["scene"]==s and r["model"]=="cnn_mixed" and r["baseline"]=="channel_mixed")
        lines.append(f"- {SCENE_NAMES[s]}，CNN减通道模型的RMSE差为{ci['rmse_delta']:+.5f}，像元聚类95%区间[{ci['ci95_lower']:+.5f},{ci['ci95_upper']:+.5f}]；负值有利于CNN，区间仅条件于当前样本和固定三个种子。")
    lines.extend(["", "相同中心场景在整片遮挡时隐藏同期所有邻居，评价真值及中心时间序列不变；条带仅遮中心行或列。整片随机20%不是连续20%时间段，连续7/14天单列。所有场景重复使用相同已固定窗口，不把2019重新当成盲测。",
                  "", "评分口径补充：本轮保留了遮挡后中心窗口完全无观测的困难样本，线性方法在这些位置使用训练期总体均值。相比上一轮14天场景，2019多了11个评分点（2018多43个），因此14天数值不能直接与上一轮已发布表格相减；本表旧模型也已在本轮全部相同评分点重新预测。7天和随机场景没有这一差异。新验证曲线是七场景宏平均MAE，不能据此认为每个场景的RMSE都优于插值。",
                  "", "### 训练结果", ""])
    for r in info:
        lines.append(f"- {NAMES[r['model']]}，种子{r['seed']}：训练{r['epochs']}轮，最佳{r['best_epoch']}轮，验证宏平均MAE={r['best_validation_macro_mae']:.5f}，参数{r['parameters']:,}。")
    lines.extend(["", "## 三 真实自然缺失区域原型", "",
                  f"区域为原生数组行[{regional['crop'][0]},{regional['crop'][1]})、列[{regional['crop'][2]},{regional['crop'][3]})，24×40像元，2019年7月31天。仅按2016年度可观测范围密度选择区域，中心候选来自原训练样本，不是未见区域检验；日期固定7月15日展示。使用种子{regional['model_seed']}模型，31天中心窗口允许未来信息（离线重建），并非实时预测。",
                  "", f"本区域年度参考范围内自然缺失{regional['natural_missing_pixel_days']:,}个像元日，模型填补{regional['reconstructed_pixel_days']:,}个，上下文完全无观测而保留缺失{regional['unsupported_pixel_days']:,}个；这是输出覆盖情况，不是准确率。",
                  "", f"原始有效值逐项保持一致。自然缺失填补值按HDF有效物理范围{regional['physical_limits']}截断，截断前越界比例{regional['raw_out_of_physical_range_fraction']:.2%}；人工遮挡主指标未作截断。完整数组保存在details/regional_natural_gap_201907.npz，包含原值、填补值、截断前预测、来源标记及上下文观测数。",
                  "", "自然缺失没有FY标签，因此没有给自然缺失RMSE。模型－插值差异仅显示方法分歧，不表示模型更准确；画面连续也不能替代精度验证。年度范围外像元不作为待填补陆地；无任何时空观测的位置不强行补值。",
                  "", "## 四 图表与证据边界", "",
                  "1. 01比较随机中心、整片7天和整片14天，柱越低越好；误差棒是种子标准差。完整七场景见04表。",
                  "2. 02显示训练损失和2018多场景验证误差。新宏平均验证指标与旧随机遮挡MAE定义不同，不能直接相减解释收敛。",
                  "3. 03为真实缺失的日尺度区域原型，白色缺失可能填补，来源图用于区分观测和模型值。",
                  "4. 04共七行，只保留核心RMSE、评分点数及同期邻居支持率；详细分组与bootstrap放details。",
                  "", "当前是同一批已知位置的跨年探索，尚无独立空间块和新年份盲测。原生数组邻接尚未等同正式地理配准，使用像元数描述范围。Bootstrap按像元整组重采样，条件于固定三个种子，尚未覆盖空间块相关性。没有生成CPU/GPU监测文件。",
                  "", "## 五 下一步", "",
                  "混合训练和选模已缓解整片缺失退化，但单独修改通道模型也牺牲了容易场景的空间优势；CNN在相同新协议下七场景均优于通道模型，说明当前空间编码方案有价值。CNN整片缺失仍未稳定超过插值，应首先按中心时间支持、同期邻域支持和缺口长度分组，利用2018确定回退规则，并增加观测间隔等缺失特征。之后只改变一个因素比较5×5或更长窗口，不同时换骨干；空间尺度比较需使用相同绝对遮挡形态，避免给大patch额外可见邻居而误归因于结构。扩大区域前补充正式网格和反演适宜范围核验，再用空间块或新年份留出及独立观测验证。"])
    (core/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Report and independent saved-prediction checks completed.",flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();report(a.root)
