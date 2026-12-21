"""Reader's guide to the selected configuration and the observed applicability limits."""
from fy3c_b2_maps import *
from matplotlib.patches import FancyBboxPatch
def architecture():
    fig,ax=plt.subplots(figsize=(13.5,7.2))
    fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.02)
    ax.axis('off')
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.text(.018,.919,'31 天的观测怎样变成一个日值',fontsize=21,weight='bold')
    ax.text(.019,.861,'入选配置   IF_2_5_31     /     仅使用 FY-3C      /     每个窗口 31 天 × 5 行 × 5 列',fontsize=11,color='#476780')
    def box(x,y,w,h,title,sub,fc,tc):
        ax.add_patch(FancyBboxPatch((x,y),w,h,facecolor=fc,edgecolor='none',boxstyle='round,pad=.008,rounding_size=.014'))
        ax.text(x+.017,y+h*.718,title,color=tc,fontsize=13,weight='bold',va='center')
        ax.text(x+.017,y+h*.325,sub,color=tc,fontsize=11,linespacing=1.55,va='center')
    def arrow(x,y,u,v):
        ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color='#708999',lw=1.6,mutation_scale=13))
    box(.02,.628,.956,.155,'输入  ·  合成湿度与轨道状态','两轨都有值时取均值，只有一轨时保留该值。另记录升轨、降轨分别有没有值，以及距前后观测的天数。','#edf2f6','#193248')
    for x in [.165,.499,.831]:
        arrow(x,.61,x,.548)
        arrow(x,.295,x,.228)
    box(.02,.313,.292,.212,'①  MLP 给出初值','根据观测条件给四种估计分配权重，\n再结合前后变化和中位数微调。','#dceaf4','#1a4d72')
    box(.35,.313,.293,.212,'②  ImputeFormer 学习修正','先学习时间变化，再加入加权邻居\n信息做空间分析，输出一个修正量。','#d7eee9','#105956')
    box(.682,.313,.294,.212,'③  当天邻居给出补充','邻居先校正平均偏差，再加权。\n只引入它与初值之差的 10%。','#f7ebd9','#865126')
    ax.text(.332,.411,'+',fontsize=20,ha='center',va='center')
    ax.text(.662,.411,'+',fontsize=20,ha='center',va='center')
    box(.02,.064,.956,.143,'输出  ·  对三次独立训练所得的预测取平均','当天没有合格邻居时，第③项取零。原始观测全部保留，仅在满足条件的缺失格上写入结果。','#193b53','white')
    save(fig,'04_模型结构')
def coverage():
    with (D1/'natural_duration.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    table=[]
    for j in [1,4,7,14,30]:
        g=[r for r in rows if int(r['min_days'])==j]
        table.append({k:sum(int(r[k]) for r in g) for k in ['known_days','added','insufficient','rejected','file_cut']})
    assert sum(r['added'] for r in table)==np.isin(flag,[2,3]).sum()
    assert sum(r['known_days'] for r in table)==(flag>=2).sum()
    fig,ax=plt.subplots(figsize=(11.6,5.45))
    fig.subplots_adjust(top=.724,left=.126,right=.71,bottom=.19)
    fig.text(.035,.91,'连续缺失越久，当前模型能填补的比例越低',weight='bold',fontsize=18)
    fig.text(.036,.824,'2019 年 7 月 13—17 日    /    研究区 525,048 个自然缺失格日    /    同一个网格缺失五天，计五个格日',color='#4d6277',fontsize=11)
    for i,(k,clr) in enumerate([('added','#087f77'),('insufficient','#dce4eb'),('rejected','#c45a54')]):
        fractions=np.array([t[k]/t['known_days']*100 for t in table])
        if i==0:
            left=np.zeros(5)
        ax.barh(range(5),fractions,.6,left=left,color=clr)
        left+=fractions
    ax.set_xlim(0,100)
    ax.set_yticks(range(5),['1–3 天','4–6 天','7–13 天','14–29 天','≥30 天'])
    ax.invert_yaxis()
    ax.tick_params(length=0,pad=8)
    ax.set_xticks([0,25,50,75,100],['0','25%','50%','75%','100%'])
    for s in ax.spines.values():
        s.set_visible(False)
    for i,r in enumerate(table):
        ax.text(103,i,f"{r['added']/r['known_days']:.2%}",ha='left',va='center',fontsize=12,weight='bold',color='#00756a')
        ax.text(118,i,f"{r['added']:,} / {r['known_days']:,}",va='center',fontsize=10)
    ax.text(103,-.72,'补入比例',fontsize=10)
    ax.text(118,-.72,'补入 / 原缺失',fontsize=10)
    fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(['#087f77','#dce4eb','#c45a54'],['已补入','观测不足','预测越界'])],
            loc='center left',bbox_to_anchor=(.02,.055),ncol=3,frameon=False,fontsize=10)
    fig.text(.427,.039,'按连续可确认的缺失时长分组，遇缺文件即截断。补入比例不代表精度。',fontsize=10,color='#526a7c')
    save(fig,'05_不同缺口的填补比例')
if __name__=='__main__':
    architecture()
    coverage()
