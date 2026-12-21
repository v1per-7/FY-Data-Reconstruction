# FY3C真实缺口与最小时空填补实验

本实验沿用固定4096像元和2014—2019年数据，先量化真实缺失时的邻域观测支持，再在相同评价目标上比较时间方法与3×3邻域输入。FY-3D与其他物理变量不参与本轮。

## 实验组成

- 全日历诊断：固定像元的2016、2018全年，统计自然缺口、同日3×3/5×5邻域及前后1/3/7天支持。缺文件日单列，年界截断缺口与完整缺口区分。
- 配对训练：2014—2017训练8000个31天窗口，2018验证2000个，2019探索性评价2000个。纯时间与3×3多通道ModernTCN各3个种子，batch32、最多60轮、patience10，仅对人为遮挡中心观测监督。
- 原协议收敛复核：保留上一轮batch64、种子20261026、原始采样随机流与适配器，将上限扩为80轮、patience10；比较同一条训练轨迹前20轮与延长后的最佳验证误差。
- 压力评价：除仅遮中心外，同步遮挡整个3×3区域的对应日期。保持中心参考值、中心可见时间序列和评分位置不变，检查对成片缺失的适用边界；压力评价不用于重新挑检查点。

## 脚本入口

- `scripts/reconstruction/run_fy3c_spatiotemporal_pilot.py`：原始HDF邻域缓存、时间与邻域模型训练及统一评价入口。
- `scripts/reconstruction/report_fy3c_spatiotemporal_pilot.py`：只读取检查点和原始数据，完成全年诊断、配对压力测试、分组评价、像元聚类bootstrap与核心图表。
- `scripts/reconstruction/run_fy3c_temporal_convergence.py`：保持原时间基线协议的单种子延长训练。
- `tests/test_fy3c_spatiotemporal.py`：相对位置、有效掩码、全缺通道数值稳定性、压力遮挡、统计去重与bootstrap核查。

3×3位置按原生数组行列排序，中心为第4通道（从0开始）。这不表示正式地理配准已确认。全缺邻居通道在适配层用中性归一化处理，避免官方实现按零计数除法；官方模型源文件保持原样。

## 启动与查看

```powershell
& 'D:\PythonEnvs\fy3c-saits\Scripts\python.exe' -u scripts/reconstruction/run_fy3c_spatiotemporal_pilot.py --output-dir outputs/experiments/fy3c_spatiotemporal_pilot/run_YYYYMMDD_vN --max-epochs 60 --patience 10 --batch-size 32

Get-Content archive/01_早期模型实验/fy3c_spatiotemporal_pilot/run_20261111_v1/run_status.json
Get-Content archive/01_早期模型实验/fy3c_spatiotemporal_pilot/run_20261111_v1/details/spatial_3x3_seed20261026/epoch_metrics.csv -Tail 5
```

原协议收敛检查应在前述GPU训练结束后串行执行：

```powershell
& 'D:\PythonEnvs\fy3c-saits\Scripts\python.exe' -u scripts/reconstruction/run_fy3c_temporal_convergence.py --output-dir outputs/experiments/fy3c_spatiotemporal_pilot/run_YYYYMMDD_vN/details/convergence_exact_seed20261026
```

只重新核算与绘图：

```powershell
& 'D:\PythonEnvs\fy3c-saits\Scripts\python.exe' -u scripts/reconstruction/report_fy3c_spatiotemporal_pilot.py archive/01_早期模型实验/fy3c_spatiotemporal_pilot/run_20261111_v1
```

日常只看`core_results/`中的3张图、1张表和README。其余数组、检查点、配置和分组分析在`details/`。不生成CPU/GPU监测文件；温度保护只在内存中运行。

## 解释原则

人工遮挡目标来自原本有效的FY观测，不是自然缺失的真值。仅遮中心时邻域支持通常明显高于真实缺失，不能将其改善幅度直接外推到自然缺失。整个patch同步遮挡是分布变化压力测试，当前模型尚未按这种遮挡训练。

2019年已被前轮实验查看，当前仍是探索性验证；固定像元按年留出不等于新区域泛化。未来日期作为上下文适用于历史重建，实时应用需要另设仅过去观测的验证。低观测及从未观测区域、全球无缝产品和0.1°有效分辨率都尚未由本轮证明。
