# 第四轮　爆破块度 X50 典型值预测

[10 页研究报告](results/X50典型值预测与复核.pdf) · [可编辑 Word](results/X50典型值预测与复核.docx) · [Excel 复核表](results/X50典型值实验复核表.xlsx) · [报告正文](实验报告.md) · [图集](results/figures/X50-figures.pdf) · [预测说明](预测说明.md)

## 根据目标选择模型

- **预测预先确定的一批工况的代表粒径**。选 `batch`，按方案二的批内典型值 a 评分。固定测试 20 组 R² 为 0.9726，三次分组五折为 0.9091，原、新两套 20 次五折分别为 0.9144、0.9052。后两套更能反映对拆分的敏感性。假如只允许对实测均值轻度调整再训练，两条分支都使用限幅标签 u 的 `capmat` 对 a 的两套 R² 分别为 0.9141、0.9038。
- **预测轻度处理值**。选独立单行的 `lightmat`，按 u 训练、寻优和评分，两套 20 次五折 R² 为 0.8689、0.8647。对应的 `batch` 按 u 评分为 0.8540、0.8508。研究包同时提供不平滑训练标签的材料回归对照，按 u 的 RMSE 略低、MAE 略高。
- **逐行预测典型值并需要区间**。选 `flex`。若要求 Pf 增大时预测非增、Xb 增大时预测非减，单行选 `mono`，固定其余批次成员时选 `guarded`。只用单一树模型时选 `mild`，它是单一的先验约束 POA-XGBoost。局部回归与批量融合都属于对论文方法的扩展，`batch` 和 `lightmat` 整体不保证单调性。
- **评价某次实测**。请看 `event` 指标。上述 `batch` 两套 R² 为 0.8092、0.8076，`lightmat` 为 0.8327、0.8311。区间应使用相应模型的 `event_*` 列。`lightmat` 等补充模型仅输出点预测。

这些分数都来自同一份历史资料。固定测试已在早期研究中使用，两套重复交叉验证也没有引入新观测。典型值的高 R² 主要来自 E 水平之间的差异。整组留出 E 时 `batch` 的典型值 R² 为 −0.3903。新地质条件、极端块度与超出输入范围的结果需独立校准。请勿用这些预测代替现场测量或作为安全界限。

## 直接使用

在包含 `poa_refine` 的项目根目录执行。原服务器先运行 `source env.sh`。新环境建议使用 Python 3.12，离线预测只需安装 `poa_refine/requirements-inference.txt` 中的依赖，无需 GPU。输出文件或目录应使用新名字。

```bash
python -m poa_refine.predict poa_refine/examples/fixed_test.csv batch.csv --stage fixed --method batch
python -m poa_refine.moderate poa_refine/examples/fixed_test.csv light.csv --stage fixed --single-only
python -m poa_refine.validate blast.csv verify_batch --stage fixed --method batch
python -m poa_refine.validate blast.csv verify_light --stage fixed --method lightmat
```

前两条分别输出 `x50_typical_m` 和 `lightmat_m`。后两条在 `scores.csv` 区分训练工况 `seen` 和模型未见工况 `new`，并输出逐工况与逐记录明细。示例为历史固定留出。**使用新数据时省略 `--stage fixed`**，模型默认加载 98 组拟合的 `full`。请先确定实际批次，多个批次应提供 `batch_id`。同批同 E 预测使用其他输入，不读取任何待测 X50。详见[输入列、单位、区间和异常提示](预测说明.md)。

轻量包剔除了原始 CSV 和研究表。模型仍保留运行局部回归所需的训练工况、观测均值和派生标签。模型和研究包均在本地使用，转交前请确认数据和论文的共享范围。

## 数据与记录

[原始实测](../blast.csv) 共 110 行。按七项输入合并为 98 组，[8 组重复输入](results/adjusted/duplicates.csv)中 7 组实测不同。所有重复观测都保留，按工况分配折号。每个折先划分后计算派生值。

| 字段 | 含义 |
|---|---|
| `x50_m`、`n`、`y` | 单次观测、工况记录数、组内实测均值 |
| `typical` 即 a | 当前子集内，同 E 组合中位数截尾、图平滑后取平均的方案二典型值 |
| `mild` 即 h | 主版树训练响应，相对 a 最多改变 0.03/√n m。相对 y 可变动更多 |
| `aux_mixed` | 主版局部回归标签 0.70a + 0.30y |
| `u` 或 `light` | 从 y 向 a 移动 70%，且相对 y 最多改变 0.03/√n m |
| `shift_from_mean_m`、`bound_from_mean_m`、`at_limit` | u 减 y 的有符号变化、绝对变化上限、是否触及上限 |

[全量 98 组处理表](results/limited/full_train_98.csv) · [110 行对照](results/limited/full_observations_110.csv) · [固定训练 78 组](results/limited/fixed_train_78.csv) · [固定测试的评价参考](results/lightmat/fixed.csv) · [离散度明细](results/limited/dispersion.csv)

全量 u 相对 y 绝对改动平均 1.52 cm，最大 3.00 cm，24 组触及各自上限。限幅针对工况均值，不针对每条实测，也不约束预测误差。全量表只供最后拟合，不能拆成训练和测试后用于评价。外层和内层的[训练记录](results/limited/)对评分行屏蔽训练响应。轻度目标研究另在评价表中独立构造 u，单行预测本身与评分批次无关。

## 实验与复核

[初始设计](方案.md) · [开发阶段定型](定型.md) · [追加对照](追补.md) · [同 E 诊断](组内诊断.md) · [轻度处理](轻度处理复核.md) · [单行追加试验](轻度单行.md)

- [重复实测补充检验](../repeat_check/README.md)在 78 个开发工况内比较了两种用重复读数估计调整比例的方法。平均改动有所减少，六种组合的 RMSE 都未优于固定比例限幅，未替换发布模型。
- 每种完整点模型有 506 套训练任务，包括固定与全量、两套各 20 次分组五折、20 次按 E 均衡三折、5 次近似工况分组五折、10 个编号前缀和 9 个 E 水平分别留一、200 次 Ward 同配额重划分。原 20 次的前三次对应论文规模的三次五折。
- POA 在各外层训练集内用 12 个体搜索 240 组不同参数，按内层三次五折 RMSE 选择。区间阶段分别对典型值与实测残差训练 19 个 LightGBM 分位点，TPE 搜索 32 组候选，以 WIS 选模型与宽度。并非每种外层设计都有区间，实际任务清单见 [extended.py](extended.py)。
- 本轮重放 4,754 套 POA 和 1,454 套 TPE，含在 100 个新增外折上重训的两种旧树对照。既有第三轮对照单独保留。统计采用全部对应折外条目合并计分，避免对不同测试规模、方差的 R² 做简单平均。按工况、编号前缀和 E 做 50,000 次配对重采样，保持预测不变。
- [主对照指标](results/review/metrics.csv) · [主版逐折结果](results/review/predictions.csv.gz) · [轻度对照指标](results/lightmat/metrics.csv) · [轻度版逐折结果](results/lightmat/predictions.csv.gz) · [区间评价](results/interval_summary.csv) · [配对比较](results/lightmat/paired.csv) · [方向检验](results/ice.csv) · [参数与校验](results/verified/)
- [主版重训](results/rebuild/summary.json)、[直接限幅版重训](results/rebuild_limited/summary.json)和[轻度版重训](results/rebuild_light/summary.json)均在单独的空目录中完成，覆盖固定、全量和三次五折。检查包含逐个候选的轨迹、模型、预测、汇总和折内明细，运行时间单独处理。

## 从头复现

建议在 Linux、Python 3.12 下使用根目录 [requirements.txt](../requirements.txt)。报告导出与外部复算另用 LibreOffice、Poppler、Noto Sans CJK SC 和 Liberation Sans。已训练包可直接运行。若要确认从头训练能复现，先用 `init` 创建新目录，不要在已装满模型和缓存的研究包内把命中缓存当作重训。

```bash
source env.sh
dir="$(pwd)/x50-clean-run"
bash poa_refine/run.sh init "$dir"
(cd "$dir" && WORKERS=12 bash poa_refine/run.sh core)
python -m poa_refine.compare "$dir"
(cd "$dir" && WORKERS=12 bash poa_refine/run.sh limited)
python -m poa_refine.compare "$dir" --bounded
(cd "$dir" && WORKERS=12 bash poa_refine/run.sh light)
python -m poa_refine.compare "$dir" --light
```

`init` 复制源文件、设计记录、原始输入和工况映射，不复制第四轮缓存与虚拟环境。上述三组可以分别运行。只要主版点模型时用 `points`。完整研究复现需保留第三轮的已训练对照，在原目录中执行以下命令。

```bash
source env.sh
study="$(pwd)/x50-all-runs"
bash poa_refine/run.sh init "$study" --refs
(cd "$study" && WORKERS=12 PREP_WORKERS=6 bash poa_refine/run.sh all)
```

`all` 会进行开发集筛选、训练、汇总、重放与报告生成，耗时明显超过核心复现。相同版本和输入中断后可继续运行，已完成的点模型从各自的 `best.json` 恢复。需要重新评价现有研究包时，`score` 汇总，`verify` 重放并重拟合，`reports` 生成报告与复核表，`package` 在根目录 `deliverables` 生成并验证两个包。更改源数据、参数或代码后应另建目录。

`WORKERS` 控制单线程树模型的进程数，`PREP_WORKERS` 控制数据准备和复核进程数。局部模型搜索、克里金与重采样使用可用 GPU。默认采样显存和利用率后优先用闲置的 5 号卡，也可设置 `BLAST_GPU=cpu`。不同硬件下并行浮点计算的末位可能不同。每个压缩包解压后可在其根目录运行 `sha256sum -c MANIFEST.sha256`。
