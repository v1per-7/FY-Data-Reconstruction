# FY-3C 表层土壤湿度日尺度重建

**当前版本为 V4，作为下一轮模型改进的固定对照。** 本分支保存训练与推理代码、推理权重、校准参数和汇总评分。已经完成六年缺失统计、观测支持量化、长缺口训练、模型消融和四个日期的全球试填。尚未完成独立站点验证或全球逐日产品生产。

## V4 如何填补

仅使用 FY-3C 自身观测。升降轨按日合成，结合有效掩膜，在 5×5 邻域内分别计算 31、61、91 天的候选估计。V3 的小型神经网络（MLP）给候选值和时间窗口分配权重，空间注意力进一步利用当天可校准的邻居。V4 再逐日组合 **91 天线性插值、V3 加空间注意力、2014—2017 年同期背景**，屏蔽不可用来源，并给出经校准的 90% 预测区间。模型使用目标日前后的观测，适用于离线回溯。

## 主要结果

2019 年空间留出区模拟缺失，按行在相同记录上比较平均绝对误差（MAE，cm³/cm³，越低越好）。上一版仅在中心 91 天全空时用历史背景。

| 场景 | 评分记录 | 上一版 | V4 | 误差降幅 |
|---|---:|---:|---:|---:|
| 连续人工遮挡 30、45、60 天 | 28,258 | 0.015553 | **0.011360** | 26.96% |
| 其中整片 5×5 遮挡 | 8,883 | 0.030150 | **0.018917** | 37.26% |
| 移植真实缺失形状 | 10,224 | 0.019363 | **0.015238** | 21.30% |

在上述长遮挡共同点上，91 天线性插值和同日邻居距平分别为 0.032007、0.019565。V4 在无可校准邻居时改善最明显。新增模块使用了部分 2018 年标签，2019 年已多次复核，尚不能把全部收益归因于网络结构。

2019 年 2、4、8、11 月各取 15 日进行自然缺口试填。208,514 个研究格的单日覆盖率从 39.0%–55.6% 提高到 74.6%–83.7%。这些比例只衡量有多少格点得到估计，无法证明真实缺测日的精度。

[同点对照](outputs/experiments/fy3c_trust_v1/details/robustness.csv) · [分组评分](outputs/experiments/fy3c_trust_v1/details/scores.csv) · [逐日覆盖](outputs/experiments/fy3c_v4_daily_2019/details/coverage.csv) · [推理脚本](scripts/reconstruction/fy3c_v4_daily.py)

## 下一步研究重点

1. **检验模型是否真正随观测条件调整。** 固定训练数据和评分点，对照固定比例、简单规则与学习权重。改变缺口长度和邻居可用性，检查权重变化是否带来可重复的误差下降。
2. **检验深度学习是否学到有用的时空变化。** 从原始序列、空间邻域和掩膜提取特征，分别移除时间或空间模块，观察长缺口误差和干湿变化恢复能力。若精简模型表现相当，优先保留精简结构。

具体实验与判断依据见[交接文档](交接文档.md)和[12 月推进计划](docs/12月推进计划.md)。暂停 TTP 和外部气象变量扩展，先完成上述对照。

## 历史研究入口（本地实验目录）

下列历史实验依赖本地数据和归档。GitHub 仅保留 V4 必要权重与少量汇总结果，完整实验目录需另行准备。

| 研究内容 | 从这里开始 |
|---|---|
| 2014—2019 年缺失统计与空间分区 | [MODIS 正式复核](outputs/experiments/fy3c_MODIS_20261215/README.md) |
| 模型基线与人工遮挡协议 | [统一对照](outputs/experiments/fy3c_imputation_benchmark/run_20261201_v1/core_results/A阶段结论.md) |
| 扩样与自适应 MLP | [训练策略结果](outputs/experiments/fy3c_long_gap/run_20261214_strategy_v1/core_results/检验方案与结果.md) |
| ImputeFormer + MLP 和双轨实验 | [B1–B2 记录](outputs/experiments/fy3c_AB_20261214_v1/details/B1-B2实验记录.md) |
| 连续五天的自然缺口试填 | [覆盖率和示例图](outputs/experiments/fy3c_B2_daily_20261215/README.md) |

## 目录结构

- `outputs/experiments/` 保存各阶段研究结果。`outputs/diagnostics/` 和 `outputs/intermediate/` 保存日历、掩膜及质量检查资料。
- `data/` 存放 FY-3C 和 MODIS 原始资料。`metadata/` 记录数据来源与[清理清单](metadata/project_cleanup_20261216.json)。
- `scripts/` 存放数据获取、预处理、探索、质检和重建代码。`tests/` 存放测试。`tmp/modis_env/` 是 MODIS 运行环境。
- `docs/` 存放研究方案与方法说明。

## 历史归档

[早期模型](archive/01_早期模型实验/) · [ERA5 辅助实验](archive/02_ERA5辅助实验/) · [早期数据探索](archive/03_早期数据探索/) · [开题及历史汇报](archive/04_开题及历史汇报/)

归档中的 SAITS 固定样本、时空邻域窗口和 2016 年观测计数仍用于复现。跨设备迁移时需同时复制上述归档、数据和实验目录。历史配置与运行日志保留当时的路径。新实验另设输出目录，避免覆盖归档。

## 现有脚本

当前模型代码集中在 [fy3c 包](scripts/reconstruction/fy3c/)。修改网络可直接看 [自适应 MLP](scripts/reconstruction/fy3c/models/blend.py)、[ImputeFormer 与 T1 残差](scripts/reconstruction/fy3c/models/residual.py) 和 [CNN＋ModernTCN](scripts/reconstruction/fy3c/models/cnn.py)。原来的脚本入口继续可用。

[重建脚本清单](docs/重建脚本清单.md) 列出了公共函数、训练与试填命令、所需数据及 59 个独立脚本的用途。

- `scripts/acquisition/download_era5_hybrid.py`：下载 ERA5-Land 日均表层土壤湿度。
- `scripts/exploration/inspect_fy3c_hdf.py`：查看单个 FY-3C HDF 的数据结构和属性。
- `scripts/exploration/plot_fy3c_vsm_overview.py`：2019年7月连续日图及1/4/7月三面板平均图（升轨、降轨、日合成），标记日内两轨较大差异，并输出四个气象季节的合成均值图；冬季为2018年12月—2019年2月。
- `scripts/quality/build_fy3c_inventory.py`：递归扫描 FY-3C HDF，生成文件级清单、逐日汇总和字段字典。
- `scripts/quality/sync_era5_land_data.py`：核查外部ERA5-Land年度数据、比较项目已有数据，按年度统一命名；默认只检查，`--apply`才复制并清理已核验的重复文件。

脚本使用自身位置解析项目根目录。当前还包含2016年全年两轨验证及2014—2019年抽样像元重建试验；各入口和更名对应见 [文件命名与入口说明](docs/文件命名与入口说明.md)。

## 当前数据

- `data/FY3C_VSM_2019`：2019年1—12月共364个FY-3C日文件，仍缺2019-06-19；已合并原11、12月目录，原厂文件名保留。同步与哈希核验见[整理记录](metadata/fy3c_2019_data_sync_20261116.json)。
- `data/FY3C_VSM_202001`：2020 年 1 月 FY-3C VSM。
- EH 重建优先读取 `data/ERA5_Land/`。目前该目录为空，脚本可按[同步清单](metadata/era5_land_data_sync_20261116.json)校验并读取项目外 2018、2019 年原文件。重跑时会重建缓存。
- `data/FY3C_VSM_2016`：2016年FY-3C日文件；训练抽样缓存使用项目外 `D:\风云数据\FY-3C_VSM` 中2014—2019年数据。

2026-11-16核查：历史SAITS、ModernTCN及CNN试验实际使用外部2019年364个日文件；中心序列、邻域窗口与评价真值均已和当前项目原始文件逐项核对一致，无需因项目副本补齐而重训。旧连续7/14天遮挡评分未覆盖12月属于窗口抽样限制，可后续补充评价；详见[历史实验核查](metadata/fy3c_2019_historical_experiment_audit_20261116.json)。

## Python 缓存

`__pycache__` 是 Python 导入或编译 `.py` 文件时自动生成的字节码缓存目录，其中的 `.pyc` 文件用于加快后续导入。它不是源代码，也不保存研究结果；删除后不会影响代码，下次运行时会自动重新生成，因此已在 `.gitignore` 中忽略。

## 运行示例

```powershell
python scripts/exploration/inspect_fy3c_hdf.py
python scripts/quality/build_fy3c_inventory.py
```

FY-3C原始日/月/季节探索可运行`python scripts/exploration/plot_fy3c_vsm_overview.py`。默认结果见[2019原始VSM探索图说明](archive/03_早期数据探索/fy3c_vsm_overview_2019/README.md)，共31张日图、3张月图和4张季节图。`--daily-month`、`--months`和`--difference-threshold`可修改月份及两轨差异提示阈值；图像采用原生数组行列，周期有效日数与均值集中保存在输出目录`details/period_means_and_counts.npz`。合成是两轨共同有效时取算术平均、单轨有效时保留该轨；这是当前项目处理规则，尚非已核实的官方唯一要求。

## SAITS 首轮土壤湿度填补试验

试验脚本为 `scripts/reconstruction/run_fy3c_saits_pilot.py`，使用作者原始SAITS核心代码；许可和上游版本在同目录的 `official_saits/`。训练控制和实时状态记录在 `fy3c_saits_training.py`，隔离环境依赖见 `requirements-reconstruction.txt`。原始HDF直接读取 `D:\风云数据\FY-3C_VSM`。

训练使用2014—2017年，验证使用2018年，测试使用2019年。首轮按单像元31天序列开展时间填补，输出人工遮挡评估、线性插值对照、训练曲线和实际缺失示例。实验定义、启动和实时查看命令见 [SAITS首轮试验说明](archive/01_早期模型实验/fy3c_saits_pilot/run_20261026_v1/试验结果说明.md)。

重复试验与31/61天窗口、随机/混合遮挡对照入口为 `scripts/reconstruction/run_fy3c_saits_comparison.py`。四种方案各运行三个随机种子，固定首轮像元和评价位置，串行使用GPU并设置75°C暂停、65°C恢复保护。试验设计和监控方法见 [重复试验与遮挡窗口对照说明](docs/FY3C_SAITS重复试验与遮挡窗口对照说明.md)。本次优先查看 [核心结果说明](archive/01_早期模型实验/fy3c_saits_comparison/run_20261102_v1/核心结果/阅读说明.md)，只需3张图和1张表；原有汇总图表及详细解读收在同次运行的 `详细归档/`，模型和训练日志随实验归档。

FY-3C 清单默认输出到：

- `metadata/fy3c_inventory.csv`：每个 HDF 文件一行，仅记录文件定位、核心产品元数据、VSM_A/VSM_D 字段结构及有效像元率。
- `metadata/fy3c_daily_inventory.csv`：每个自然日一行，仅记录文件数、升降轨是否存在、两轨有效像元率和日期状态。
- `metadata/fy3c_inventory_fields.csv`：上述两个清单的字段名称、类别、含义和单位。

脚本可用 `--input-dir`、`--output-file`、`--daily-output-file` 和 `--field-output-file` 修改输入输出路径。使用 `--existing-dates-only` 时，逐日清单不再补齐没有文件的日期。

## ModernTCN纯时间基线

入口为 `scripts/reconstruction/run_fy3c_moderntcn_baseline.py`，复用前轮固定的4096像元、训练/验证/测试划分与遮挡位置。31/61天输入各3次随机种子，与同长度SAITS及线性插值逐项配对比较。官方模型代码及MIT许可位于`official_moderntcn/`，环境依赖统一为`requirements-reconstruction.txt`。

说明和启动/监控命令见 [ModernTCN基线试验说明](docs/FY3C_ModernTCN基线试验说明.md)。主要结果入口为 [ModernTCN结果解读](archive/01_早期模型实验/fy3c_moderntcn_baseline/run_20261109_v1/README.md)，只查看3张图和1张表即可。FY3D本轮仅检查文件与元数据，不参与训练或评价。

## 真实缺口与最小时空填补实验

已完成2016、2018固定4096像元的全年邻域支持统计，原协议ModernTCN延长训练复核，以及纯时间与3×3通道模型各3次配对训练。仅遮中心时邻域输入明显改善，整个patch同步遮挡时则退化；下一步优先改进训练缺失模式和缺失信息编码。

主要阅读[核心结果与下一步路线](archive/01_早期模型实验/fy3c_spatiotemporal_pilot/run_20261111_v1/core_results/README.md)，保留3张图、1张表。脚本、配置和运行方式见[时空填补实验说明](docs/FY3C时空填补初步实验说明.md)。本轮不生成CPU/GPU监测文件。

## 缺失形态、混合遮挡与二维空间原型

2016年缺失形态统计入口为`scripts/quality/analyze_fy3c_missing_morphology.py`，支持`--years`扩展；按全年FY可观测范围分析几何形态、时间持续性与邻域支持，缺文件日单独处理。优先查看[2016统计结果](outputs/diagnostics/fy3c_missing_morphology/2016/core_results/README.md)，保留2张图、1张表。

训练入口为`scripts/reconstruction/run_fy3c_cnn_moderntcn.py`，使用同一批历史窗口，对比混合遮挡的通道ModernTCN与显式二维CNN＋ModernTCN，各3个随机种子；按2018七类场景选模，并输出2019年7月区域真实缺失填补原型。查看[核心图表与解释](archive/01_早期模型实验/fy3c_cnn_moderntcn/run_20261113_v1/core_results/README.md)和[复现、状态与字段说明](docs/FY3C缺失形态与CNN时空填补实验说明.md)。只使用FY自身VSM与有效掩膜，不生成硬件监测文件。

## 2018开发与2019全年EH填补比较

入口为`scripts/reconstruction/run_fy3c_eh_comparison.py`，环境依赖见`requirements-eh.txt`，当前解释器为`D:\PythonEnvs\fy3c-eh\Scripts\python.exe`。2018年按季度交叉验证ERA5订正关系与EH配置，冻结后对2019全年比较线性插值、订正ERA5直接填补、仅FY EH及FY＋ERA5 EH。四类人工遮挡在固定4096像元评分，真实缺口输出覆盖全部365天的全球原生网格实验文件；未来日期可作参考，属于离线重建。

优先查看[三张核心图、一张表与解读](archive/02_ERA5辅助实验/fy3c_eh_comparison/run_20261116_v1/core_results/README.md)。[年度NetCDF](archive/02_ERA5辅助实验/fy3c_eh_comparison/run_20261116_v1/products/FY3C_EH_comparison_2019_daily_provisional.nc)保留四方法、来源与质量标记及原始观测。ERA5按面积聚合，但EPSG:6933定位仍属临时假设；只在2018年度FY可观测域内尝试填补，尚非全球陆地无缝或0.1°正式产品。详细配置、区域订正系数、月指标和检查位于同次运行`details/`，不生成硬件监测文件。

```powershell
# 新实验使用新的输出目录；不覆盖既有配置和结果。
& 'D:\PythonEnvs\fy3c-eh\Scripts\python.exe' scripts/reconstruction/run_fy3c_eh_comparison.py --output outputs/experiments/fy3c_eh_comparison/run_YYYYMMDD_vN
# 只重新生成本轮汇报图表：
& 'D:\PythonEnvs\fy3c-eh\Scripts\python.exe' scripts/reconstruction/run_fy3c_eh_comparison.py --stage report
```
