# FY 卫星 VSM 长期重建

本项目用于研究 FY-3C MWRI 土壤湿度产品的空间缺失填补，以及利用 ERA5-Land、FY-3D MWRI 等多源数据构建 2019-2027 年全球日尺度 FY 卫星 VSM 产品。

详细研究设计见 [研究路线](docs/研究路线.md)。骤旱识别不是当前主线，相关旧代码仅保留在 `archive/flash_drought/` 中。

## 目录结构

```text
VSM_reconstruction/
|-- data/                       # 原始和阶段性数据（当前保持原目录）
|-- docs/                       # 研究路线和项目文档
|-- scripts/
|   |-- acquisition/            # 数据下载
|   |-- preprocessing/          # FY-3C、ERA5-Land 预处理
|   |-- exploration/            # 数据结构检查和探索性绘图
|   `-- quality/                # 数据清单和质量检查
|-- metadata/                   # 数据清单及字段说明
|-- outputs/
|   `-- figures/                # 图片结果
|-- archive/
|   `-- flash_drought/          # 非当前研究主线的旧代码
|-- requirements.txt
`-- README.md
```

## 现有脚本

- `scripts/acquisition/download_era5_hybrid.py`：下载 ERA5-Land 日均表层土壤湿度。
- `scripts/preprocessing/preprocess_fy3c_monthly.py`：读取 FY-3C 月度 HDF，完成质量控制、升降轨统计与月尺度探索。
- `scripts/preprocessing/preprocess_era5_land.py`：读取 ERA5-Land NetCDF，转换经度并计算统计量。
- `scripts/exploration/explore_hdf.py`：查看单个 FY-3C HDF 的数据结构和属性。
- `scripts/exploration/analyze_vsm.py`：分析单日 FY-3C 升降轨 VSM。
- `scripts/exploration/explore_full.py`：对少量 FY-3C 样本进行对比绘图。
- `scripts/quality/build_fy3c_inventory.py`：递归扫描 FY-3C HDF，生成文件级清单、逐日汇总和字段字典。

脚本使用自身位置解析项目根目录，不再依赖旧项目文件夹名。当前示例数据仍以 2019 年 11 月至 2020 年 1 月为主，后续应将年月等参数改为命令行配置，以支持 2014-2027 年批处理。

## 当前数据

- `data/FY3C_VSM_201911`：2019 年 11 月 FY-3C VSM。
- `data/FY3C_VSM_201912`：2019 年 12 月 FY-3C VSM。
- `data/FY3C_VSM_202001`：2020 年 1 月 FY-3C VSM。
- `data/FY3C_VSM_2020_1.1-2`：2020 年 1 月 1-2 日探索样本。
- `data/ERA5_Land`：对应月份的 ERA5-Land `swvl1` 日均数据。

## Python 缓存

`__pycache__` 是 Python 导入或编译 `.py` 文件时自动生成的字节码缓存目录，其中的 `.pyc` 文件用于加快后续导入。它不是源代码，也不保存研究结果；删除后不会影响代码，下次运行时会自动重新生成，因此已在 `.gitignore` 中忽略。

## 运行示例

```powershell
python scripts/exploration/explore_hdf.py
python scripts/exploration/analyze_vsm.py
python scripts/preprocessing/preprocess_fy3c_monthly.py
python scripts/preprocessing/preprocess_era5_land.py
python scripts/quality/build_fy3c_inventory.py
```

图片输出到 `outputs/figures/`。

FY-3C 清单默认输出到：

- `metadata/fy3c_inventory.csv`：每个 HDF 文件一行，仅记录文件定位、核心产品元数据、VSM_A/VSM_D 字段结构及有效像元率。
- `metadata/fy3c_daily_inventory.csv`：每个自然日一行，仅记录文件数、升降轨是否存在、两轨有效像元率和日期状态。
- `metadata/fy3c_inventory_fields.csv`：上述两个清单的字段名称、类别、含义和单位。

脚本可用 `--input-dir`、`--output-file`、`--daily-output-file` 和 `--field-output-file` 修改输入输出路径。使用 `--existing-dates-only` 时，逐日清单不再补齐没有文件的日期。
