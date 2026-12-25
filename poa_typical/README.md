# 方案二 · 用论文的两阶段方法预测 X50 典型值

[12 页报告 PDF](results/X50典型值两阶段实验报告.pdf) · [可编辑 Word](results/X50典型值两阶段实验报告.docx) · [Markdown](实验报告.md) · [Excel 复核表](results/X50论文方法实验复核.xlsx) · [预测与实测复核](预测说明.md)

**主实验采用论文的鹈鹕优化算法（POA）和先验约束 XGBoost。** 第二阶段按论文的 TPE 和残差分位数 LightGBM 方法给出区间与超限概率。使用方案二的批内平滑典型值作监督目标，另保留原始工况均值和单次实测两种评分。原始数据和前两轮成果不变。

## 主要结果

以下均用未参与该次训练的工况评价，第一行单列训练拟合。长度单位为 m。重复验证按逐条折外预测合并计分。

| 评价条件 | 参考值 | 计分条目 | RMSE | MAE | R² |
|---|---|---:|---:|---:|---:|
| 固定训练 | 典型值 | 78 | 0.01786 | 0.01232 | 0.9893 |
| 固定留出 | 典型值 | 20 | 0.03320 | 0.02788 | 0.9518 |
| **三次分组五折** | **典型值** | **294** | **0.06100** | **0.03969** | **0.8796** |
| 20 次分组五折 | 典型值 | 1,960 | 0.05790 | 0.03827 | 0.8882 |
| 相近工况整组留出，五次五折 | 典型值 | 490 | 0.06118 | 0.04116 | 0.8786 |
| 固定留出 | 原始工况均值 | 20 | 0.05943 | 0.04205 | 0.8662 |
| 三次分组五折 | 原始工况均值 | 294 | 0.08594 | 0.05452 | 0.7972 |
| 三次分组五折 | 单次实测 | 330 | 0.08468 | 0.05529 | 0.7872 |

- 原始数据有 110 条实测，按七项输入精确合并为 98 个工况。8 个工况各有多次实测，其中 7 组输出不同，最大极差 0.16 m。全部实测保留，未按预测误差剔除。全量平滑后，同一 E 内的合并标准差由 0.08738 m 降至 0.02996 m。4 个工况的标签改动超过 0.10 m。
- 论文流程的主结果用三次分组五折。每个外层训练集内另做三次五折选参。扩展到 20 次时包含前 3 次。相近工况检验把原始七项输入差异均在 5% 以内的 14 对连成分量，内外层均按分量拆分。
- 固定划分在此前工作中已查看过。原论文只描述了分层原则，未附完整测试名单，本项目沿用既有 Ward 九簇、78 组训练和 20 组留出。200 次同配额重划分后，主模型 R² 中位数为 0.8851，第 10 至 90 百分位为 0.7600 至 0.9474。
- 采用 70% 典型值和 30% 实测均值混合标签训练的扩展，固定留出 R² 为 0.9720，20 次分组五折为 0.8825。200 次重划分仅 3 次达到 0.9720 对应的未取整分数。上轮方案二融合模型在同一 20 次五折为 0.9070。此次按研究要求保留论文方法作为主模型。
- 三次分组五折中，典型值 80% 区间的覆盖率为 84.01%，平均宽度 0.13666 m，95% 区间的覆盖率为 95.24%。同一 80% 区间只覆盖 76.36% 的单次实测。另用单次残差独立训练的区间覆盖 83.33%，平均宽度 0.18392 m。
- 全量版点模型未使用 Pf。单调约束允许完全平坦的响应。未见 E 整组留出时，主模型的典型值 R² 为 −0.6243。原表缺少核实的矿山编号，编号前缀与 E 只是来源代理。现有结果不足以判断改变单耗的因果效应或新场地精度。

## 数据与流程

[原始数据](../blast.csv) · [原论文](../基于先验约束的XGBoost爆破块度预测与区间预测.pdf) · [实验前方案](方案.md) · [后续扩展说明](扩展说明.md)

1. 在每次划分之后分别生成训练和评价标签。相同 E 下枚举三元组合，按中位数 ±0.10 m 截尾，在组合内按输入距离做图平滑，对所有含本工况的组合取平均。只有两项时用二元组合，单项回到均值。同一工况的评价典型值可随批次变化。预测时不需要同批其他工况的 X50。
2. 用 T/D = (T/B) × (B/D) 构造六输入。在 Pf 方向单调非增，Xb 方向单调非减。POA 每次允许评价 240 个不同配置，优化三次五折 RMSE 的算术平均。原文未列出初始位置，沿用项目六组经验参数，加六组随机参数。
3. 固定点模型的超参数，各内层训练折重新拟合点模型，生成残差和可选的两个扰动副本。每次 TPE 评价 32 组不同配置，前 10 次为初始采样。分别训练 19 个分位模型，比较 8 档尺度修正，按加权区间评分 WIS 选参。额外训练单次残差分布。直接分位模型的尺度修正固定为 1。
4. 固定版仅拟合 78 组。默认推理版采用 98 组全量重训。**全量平滑表只用于全量重训**，交叉验证必须从 `blast.csv` 重新开始。新数据评价可直接运行 [验证脚本](validate.py)，该脚本先分开已见与新输入，再分别生成参考值。

| 要查看的内容 | 文件 |
|---|---|
| 处理后的训练与测试表 | [训练 78](results/adjusted/fixed_train_78.csv) · [测试 20](results/adjusted/fixed_test_20.csv) · [全量重训 98](results/adjusted/full_train_98.csv) |
| 逐条追溯 | [110 条实测](results/observations.csv) · [98 组改动](results/conditions.csv) · [离散度](results/dispersion.csv) |
| 论文主模型 | [主要成绩](results/core/scores.csv) · [逐工况](results/core/conditions.csv) · [逐次实测](results/core/observations.csv) |
| 调参依据 | [POA 搜索空间](results/point/space.json) · [固定版 POA](results/point/poa/fixed/trace.csv) · [固定版 TPE](results/interval/rq/fixed/trials.csv) · [全量版参数](results/point/poa/full/best.json) |
| 全部对照 | [点预测](results/review/point_metrics.csv) · [逐折成绩](results/review/point_folds.csv) · [区间及消融](results/review/interval_metrics.csv) · [概率分档](results/review/reliability.csv) |
| 敏感性检验 | [200 次分层重划分](results/resplit/summary.csv) · [40 个搜索种子](results/stability/summary.csv) · [配对重采样](results/review/bootstrap.csv) · [图表](results/figures/) |
| 验证记录 | [深度复核](results/verification.json) · [空目录重训文件对照](results/clean_replay.json) · [数据与方案校验值](results/protocol.json) · [推理速度](results/inference.csv) |

`results/inner_targets.csv.gz` 和 `results/outer_targets.csv.gz` 保存每个常规任务的折划分及派生值。 `results/point/方法/任务` 和 `results/interval/方法/任务` 分别保存点模型与区间模型的搜索轨迹、最优参数、内层预测和外层结果。各任务以 `role` 区分训练与测试，应只按相应行评分。 `ward_91000` 至 `ward_91199` 为额外的 200 次敏感性试验。

## 运行

在项目根目录执行。当前服务器已有环境。新环境可使用 Linux 和 Python 3.12，创建 `.venv` 后执行 `python -m pip install -r requirements.txt`。完整训练使用 PyTorch，GPU 可选。报告需要中文字体，使用 Noto Sans CJK SC、Droid Sans Fallback 和 Liberation Sans。Word 转 PDF 和 Excel 外部复算使用 LibreOffice。已有模型的离线推理只需 [精简依赖](requirements-inference.txt)。

```bash
source env.sh
python -m poa_typical.predict poa_typical/examples/example.csv prediction.csv
python -m poa_typical.validate blast.csv validation_fixed --stage fixed
bash poa_typical/run.sh verify
```

验证脚本输出目录需为新路径。结果列、参数和两套区间的含义见 [预测说明](预测说明.md)。

| 命令 | 作用 |
|---|---|
| `bash poa_typical/run.sh core` | 仅主模型，固定、全量和三次分组五折，含典型值与单次实测的区间，汇总在 `results/core` |
| `bash poa_typical/run.sh all` | 全部训练、对照、消融、重划分、搜索稳定性、导出、深度复核和报告 |
| `bash poa_typical/run.sh verify` | 检查已有完整结果、划分、评分、预算与模型重载 |
| `bash poa_typical/run.sh deep` | 再回放全部 POA 搜索提议，并重拟合每套选中的 XGBoost 和分位模型 |
| `bash poa_typical/run.sh reports` | 从已有完整结果重建 8 幅图、复核表、Markdown、Word 和 PDF |
| `bash poa_typical/run.sh package` | 在 `deliverables` 重建完整研究包、轻量预测包及 SHA-256 清单 |

训练从已完成的任务继续，同一参数方案下以各任务的 `best.json` 为完成标识。已有结果时不要用更换种子或只改部分代码的方式混合缓存。无缓存复现实验请创建新目录，原项目不动。

```bash
source env.sh
bash poa_typical/run.sh init new_run
(cd new_run && unset PYTHONPATH && WORKERS=16 bash poa_typical/run.sh core)
python -m poa_typical.compare new_run
```

同环境下已在空目录重跑主流程，对照 17 套点模型任务、34 套分位任务、模型文件、派生表和核心汇总，共 241 个文件逐字节一致。训练用时、CPU 型号和其他机器信息不参与对照。不同软件版本、指令集和压缩库可能产生字节差异，需再比较数值。

按可用 CPU 设置 `WORKERS`，默认 16。树模型每个拟合用一个 CPU 线程，并行外层任务。GPU 自动优先 5 号，繁忙时选其他空闲卡，找不到合适的显卡时回退 CPU。用 `BLAST_GPU=cpu` 可以禁用 GPU。本轮 BPNN 使用 6 号 RTX 5090，重采样先使用 5 号卡，加入同 E 典型值基准后的最终重采样使用 6 号卡。最终一轮按工况、编号前缀、E 分别重采样 50,000 次。

验证覆盖 206 套常规训练任务和 200 套重划分。共核对 994 条 POA 搜索轨迹、34 次基于已有候选的响应筛选、586 次 TPE 搜索和 417,965 行分位向量。复核表共 22 张工作表，6,586 个公式已通过 LibreOffice 重新计算，最大绝对差约 1.42 × 10⁻¹⁴。交叉验证不能替代新增独立观测。
