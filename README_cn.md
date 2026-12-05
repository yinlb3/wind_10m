<p align="center" style="font-size: 24px; border: none;">
  <a href="README.md">English</a> | <strong>中文</strong>
</p>

# wind_10m

本仓库实现基于 LightGBM 和角度编码策略的 ECMWF 10 米风速、风向预报后处理，
包括站点观测清洗、特征对齐、模型训练、交叉验证、检验表和图件生成。

流程与具体数据集解耦。当前以 2019–2024 年的 2411 站数据集作为参考样例，
质控后使用 2187 站完成六折实验。

## 环境要求与安装

最低依赖版本要求 Python ≥ 3.11，所有依赖均在 `requirements.txt` 中使用
大于等于版本约束：

```bash
git clone https://github.com/yinlb3/wind_10m.git
cd wind_10m
pip install -r requirements.txt
```

## 输入数据

### 目录结构

当前数据适配器读取逐站 NWP NumPy 数组和逐站观测 CSV：

```text
NWP 目录/
  data站号.npy          # 参考形状：(4384, 52, 31)

观测目录/
  站号.csv              # 逐小时观测
  2024/站号.csv         # 可选的额外观测文件
```

观测 CSV 必须包含以下列：

```text
Station_Id_C, Datetime, PRE_1h, WIN_D_Avg_10mi, WIN_S_Avg_10mi
```

站号由文件名确定，NWP 和观测文件按站号匹配。参考数据集的 52 个原始时效、
31 列因子布局及特殊缺测码见 `docs/guide_cn.md`。

### 本机配置

新建 `config/config.2411.local.yaml`，填写实际输入和输出目录：

```yaml
paths:
  data_dir: '/path/to/nwp'
  sta_dir: '/path/to/obs'
  cache_dir: '/path/to/cache'
  pred_dir: '/path/to/predictions'
  result_dir: '/path/to/results'
  station_list: '/path/to/results/qc/stations_ok.txt'

cache:
  mode: none
```

该文件已被 Git 忽略。评估时效网格由数据集 YAML 的 `lead.grid_start`、
`lead.grid_end`、`lead.grid_step` 决定，不是运行开关；`cache.mode: none`
表示不建立持久缓存。通用默认参数位于 `config/base.yaml`，参考数据集参数位于
`config/datasets/2411.yaml`。

## 复现参考实验

以下命令均在项目根目录执行，并按顺序运行：

```bash
# 1. 观测清洗与站点质控，生成 stations_ok.txt
python qc_stations.py

# 2. 六折留一年训练与预测
python train.py

# 3. 共同样本检验及分组统计
python verify.py

# 4. 互信息矩阵与图件
python compute_mi.py
python plot.py
```

每折包含 ECMWF-IFS、PDFM、MLR、LightGBM-A（角度编码）和
LightGBM-B（矢量分解）五个模型。

小样本检查时，训练和检验必须使用相同的 `--limit`；冒烟输出不属于正式
实验结果。

## 输出文件

输出位置由本机 YAML 中的 `paths` 决定。参考配置使用：

| 内容 | 目录 |
|---|---|
| QC 表格及站点清单 | `docs/results/qc/` |
| 逐模型、逐年份预测 | `<pred_dir>` |
| 总体与分组检验表 | `docs/results/tables/` |
| 图 1–5 | `docs/results/figures/` |
| 可选逐站缓存 | `<cache_dir>` |

参考实验的指标定义、共同样本口径和已核验数值见 `docs/guide_cn.md`。

## 观测数据下载

已有观测 CSV 时无需执行本步骤。使用 CMADaaS 下载国家站逐小时观测：

```bash
python download_obs.py --national --batch-size 30 \
  /path/to/sta 20160101 20261111
```

自定义站表使用：

```bash
python download_obs.py --station-info /path/to/stations.csv \
  --batch-size 30 /path/to/sta 20160101 20261111
```

真实下载需要本机 `~/.nmcdev/config.ini` 凭据文件；只有实际请求时才加载
第三方客户端，离线流程和合成测试不依赖该文件。

下载器采用串行请求和半年切片。再次执行相同命令可从
`.download_state.json` 恢复，不重复已完成的时间片。失败不会删除临时文件；
只有显式指定 `--restart` 才重置未完成任务。整段无观测的站输出表头空 CSV。
运行状态和日志说明见 `docs/guide_cn.md`。

## 缓存配置

持久缓存为可选项。建立前应先估算容量：

```bash
python cache_size.py --stations 2233 --hours 24
```

| `cache.mode` | 保存内容 | 参考大小 | 适用场景 |
|---|---|---:|---|
| `none` | 不写文件 | 0 | 一次性实验、最小磁盘占用 |
| `obs` | `dir/spd/pre` | 2.63 GiB | 磁盘有限，特征按需重算 |
| `full` | `x/dir/spd/pre` | 25.38 GiB | 反复实验、统一和分时效方案 |

参考大小基于 2233 站、4384 样本、24 时次和 26 个因子。其他数据体量可用
`--stations`、`--samples`、`--hours` 和 `--features` 估算。

在本机 YAML 中选择 `obs` 或 `full` 后执行：

```bash
python build_cache.py
```

## 使用其他数据集

1. 按上述目录结构准备逐站 NWP 和观测文件。
2. 复制或修改 `config/datasets/2411.yaml`。
3. 核对 `constants` 中的时间轴、`lead` 中的时效、`features` 中的因子布局，
   以及 `obs` 中的特殊码和清洗规则。
4. 设置本机路径，运行容量估算和 QC。
5. 小样本验证通过后再运行全站、全折实验。

仅改变站点数量不需要修改模型代码。原始列布局或文件格式不同，需要调整
`DatasetAdapter`。

## 扩展功能

```bash
# 统一、分时效、分站、分站分时效四方案对比
python benchmark_schemes.py

# 3–240 h、逐 3 h 风预报产品
python predict_product.py

# 可选 OTS 风速订正（仅方案一）
python -m experiments.ots_experiment
```

方案二使用按站一次读取、按时效落盘的可续跑缓存，避免逐时效重复扫描
站点。可用 `--work-dir` 指定检查点目录、`--result-dir` 隔离输出，并用
`--lead-workers` 控制方案二外层并行。

扩展代码已通过小样本检查，但尚未形成全量正式结果。十天产品在 72 h 后
使用线性插值；四方案与产品都还需要在 80 时次网格上全量运行。

## 测试

```bash
python -m unittest discover -s tests -v
```

测试使用临时合成数据，覆盖配置、命令入口、数据适配、缓存以及下载失败恢复。

## 文档

- `docs/guide_cn.md`：参考数据、复现结果、缓存、下载和扩展参数。
- `AGENTS.md`：开发规范、验证要求和安全边界。

## 端到端复现

锁定版本见 `requirements.txt`，`environment.yml` 可创建配套的 conda 环境。

```bash
bash reproduce.sh                    # Linux 与 macOS
```

Windows 下用同一解释器逐条执行 `reproduce.sh` 中的 `python -m core ...` 命令。

## 引用与许可

代码以 MIT 协议发布，见 `LICENSE`。

配套论文：

> 基于LightGBM和角度编码策略的风速风向短期预报方法

图 1–5 由 `plot.py` 依据 `verify.py` 写出的检验表生成；引用信息见 `CITATION.cff`。

- 作者：yinlb
- 邮箱：yinlb3@foxmail.com

最后更新：2026-12-05
