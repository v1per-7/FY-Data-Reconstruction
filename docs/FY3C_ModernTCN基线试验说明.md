# FY3C ModernTCN纯时间基线试验说明

## 目的与官方来源

增加一个时间卷积基线，检验在相同FY-3C观测和人工缺失条件下，ModernTCN与SAITS、线性插值的差异。本试验不加入空间邻域、ERA5、FY3D或其他指标。

论文：ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis，ICLR 2024 Spotlight。官方仓库 https://github.com/luodhhh/ModernTCN ，固定提交 `56a9a2c018385cd5acef015378cae7f084d1b11c`。模型代码位于 `scripts/reconstruction/official_moderntcn/`；只修改包内相对导入，MIT许可和逐文件哈希保留。

## 数据和比较规则

直接复用 `archive/01_早期模型实验/fy3c_saits_comparison/run_20261102_v1/prepared_data.npz`，不重新筛像元或抽取测试位置。

- 4096个固定像元由2014—2017训练期有效观测筛选；升降轨共同有效时取算术均值，只有单轨有效时保留该轨。
- 训练2014—2017，每年2000个窗口，共8000个；验证2018年2000个，测试2019年2000个。原始31天窗口至少5个有效观测。
- 输入长度31或61天。61天在同一31天核心前后各增加15天；跨年部分保持缺失，不越过训练、验证、测试边界取数据。所有测试只在相同31天核心计算。
- 使用相同3个种子 `20261026/20261027/20261028`。训练每批动态随机遮挡核心有效值的20%，保留自然缺失；与历史SAITS的A、C方案对应。
- 固定评价随机20%以及1/3/7/14天连续缺口。缺口中的自然缺失没有参考值，不参与误差；同长度模型与插值必须评价同一像元、日期和观测值，程序逐项断言。
- 用2018固定随机遮挡MAE选择每次训练的检查点；用2018五场景MAE等权均值、再跨种子平均选择31/61天方案。在本轮计算2019预测前冻结选择。2019已经在前两轮被查看，因此当前仍为探索性比较。

## 模型及训练

纯一维时间模型：单stage、单block，宽度32，深度卷积核31及重参数化小核5，patch/stride均为1，dropout0.1。每次只输入一个像元的一条序列，通道数1。保留官方基于可见掩码的实例归一化和原始卷积骨干，推理输出还原可见观测。

损失采用官方填补实现的MSE，但只在“人为遮挡且原本有观测”的位置计算；不可把自然缺失填0后当作真值训练。SAITS历史方案采用MAE形式的ORT+MIT，因此结果是两种方法配置的对照，不是仅替换骨干且其他因素完全一致的消融。

Adam学习率0.001、batch64、最多20轮，验证MAE连续5轮不改善则提前停止，恢复最佳检查点。与前轮相同训练预算，未按测试结果调参或追加轮数。20轮可能不足以保证所有配置充分收敛，应结合验证曲线说明。

## 启动与监控

依赖文件：`requirements-reconstruction.txt`，继续使用现有 `D:\PythonEnvs\fy3c-saits` 环境，无需安装PyPOTS。串行执行6次训练；GPU显存上限为65%，每批轻微限速，温度达到75°C暂停、降至65°C恢复。温度读取失败则停止。

```powershell
& 'D:\PythonEnvs\fy3c-saits\Scripts\python.exe' -u scripts/reconstruction/run_fy3c_moderntcn_baseline.py --output-dir outputs/experiments/fy3c_moderntcn_baseline/run_YYYYMMDD_vN

Get-Content archive/01_早期模型实验/fy3c_moderntcn_baseline/run_20261109_v1/suite.log -Tail 20 -Wait
Get-Content archive/01_早期模型实验/fy3c_moderntcn_baseline/run_20261109_v1/suite_status.json
Get-Content archive/01_早期模型实验/fy3c_moderntcn_baseline/run_20261109_v1/gpu_status.json
```

若要安全停止，在运行目录创建`STOP`文件；程序在下一批次边界停止。新试验应使用新的`run_日期_vN`目录。已完成单次训练可在配置和数据哈希相同的情况下跳过；部分完成但没有检查点完成标记的训练会拒绝覆盖，改用新目录。

只重新生成已有结果的图表、不训练：

```powershell
& 'D:\PythonEnvs\fy3c-saits\Scripts\python.exe' scripts/reconstruction/report_fy3c_moderntcn_baseline.py archive/01_早期模型实验/fy3c_moderntcn_baseline/run_20261109_v1 --reference archive/01_早期模型实验/fy3c_saits_comparison/run_20261102_v1
```

## 精简输出

`core_results/`：误差比较图、验证曲线图、7天缺口示例图、核心指标CSV和README解读。`details/`保存6次训练、检查点、配对核查、按观测频次分组和像元聚类置信区间，日常不必逐一查看。

MAE/RMSE/Bias单位为cm³/cm³；Bias为估计减FY参考。总体Pearson跨全部被遮挡评价点计算，并非逐像元年内时间相关。指标先按种子分别计算，再给出均值、标准差。自然缺失无真值，当前精度不能等同于地面观测精度或全球无缝产品质量。
