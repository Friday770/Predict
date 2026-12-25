# 爆破块度 X50 对比实验

[两页论文表格](论文对比表.md) · [表 3～6 可编辑 Word](results/X50论文对比表.docx) · [表格 PDF](results/X50论文对比表.pdf) · [九页对比报告](results/X50第四轮对比实验.pdf) · [报告 Word](results/X50第四轮对比实验.docx) · [Excel 复核表](results/X50对比实验复核表.xlsx) · [八幅图](results/figures/X50对比实验图集.pdf)

## 主要结果

以相同的 40 次分组五折评估方案二典型值。批量融合模型的误差小于论文方法及六个基准。原均值材料回归、五模型等权和内层非负组合的典型值 RMSE 更低，三者与批量版的差值按来源前缀成组重采样均跨零。

| 方法 | 折外 RMSE (m) | 折外 MAE (m) | 折外 R² |
|---|---:|---:|---:|
| 原均值材料回归 | 0.05170 | 0.03377 | 0.9119 |
| 五模型等权 | 0.05178 | 0.03403 | 0.9116 |
| 内层非负组合 | 0.05207 | 0.03413 | 0.9106 |
| 第四轮批量融合 | 0.05233 | 0.03465 | 0.9097 |
| 论文 POA-XGBoost 加同批变换 | 0.05853 | 0.03867 | 0.8871 |
| 论文 POA-XGBoost | 0.06000 | 0.03954 | 0.8813 |

第四轮相对同折重训的论文方法，RMSE 下降 12.78%，MAE 下降 12.36%。相同点预测直接评价单次实测时 R² 为 0.8084，去同批变换后为 0.8252。使用批量版需定义实际批次，预测依赖同批其他输入。仅树分支施加方向约束，整体未保证单调。整组弹性模量 E 留出时，批量版的典型值 R² 为 −0.3903。

标称 80% 时，第四轮典型值区间覆盖 85.23%，平均宽度 0.12809 m，WIS 为 0.01519 m。论文残差法的这三项为 84.57%、0.14084 m、0.01773 m。关闭尺度修正使批量版覆盖率降至 33.34%。关闭增强后 WIS 为 0.01505 m，配对差异范围包含零。

## 对照和验证方法

- [实验设计](设计.md)和[补充设计](补充设计.md)列出本轮比较范围。原始数据保留 110 条记录。依据七项输入完全一致得到 98 个工况，其中 8 个有重复，7 个同输入异输出。详见 [重复工况](results/scores/repeated_inputs.csv) 和 [逐条原始值](results/scores/observations.csv)。
- 在训练、验证子集内各自按同 E 组合平滑，求出典型值。外层验证标签由留出子集的实测构造，用于评分。模型预测只用训练数据及允许的待预测输入。评分典型值依赖批次组成。40 次五折中它与该工况原均值的平均绝对差为 0.03083 m，最大为 0.41185 m。详见 [调整幅度](results/scores/reference_changes.csv)。未按预测误差删改实测。
- 主表比较同一批次与同一目标上的折外预测。固定划分为原有的 78/20 历史回放。首三次五折已计入原 20 次。原 20 次与新增 20 次使用种子 612071 至 612090、732401 至 732420，内层为 8040 至 8042。共 3,920 条典型值或工况均值记录，4,400 条实测记录。合并预测重算 RMSE、MAE 和 R²。相同历史工况曾用于开发，重复验证不增加独立样本量，也不构成独立矿山外测。
- 论文原值针对不同评分口径，原文未给出完整测试编号和全部对照搜索空间。本文在项目既定划分上按方案二重训。固定划分及首 15 个外折沿用第三轮已完成的对照。其余 185 个外折均补齐，按同样代码核对。第四轮批量模型和既有强对照沿用已保存的模型预测，没有用外层成绩重新分配权重。
- 论文方法用先验约束 XGBoost，T/D = (T/B) × (B/D)。第四轮在训练有同 E 支持时融合 10% 树和 90% 局部回归，其后执行批内变换。没有同 E 训练支持时以树回退。对其他模型增加相同变换时，保持各自已选超参。独立 XGBoost 的三项消融重新寻优。第四轮自身的消融固定完整模型已选参数。
- 每个 POA 搜索用 12 个体、240 个不同组合，以内层三次五折的平均 RMSE 为目标。区间模型用 19 个分位点，按内层 WIS 进行 32 组 TPE 搜索。直接法 κ 固定为 1，附加校准对相同 32 组候选重选参数和 κ。各自的实测分布分别训练。Brier 以严格大于 0.20 m 为超限。
- 优化器针对独立模型与批量融合各用固定划分和首三次五折。各算法同一起点、同一 240 组预算，种子 20260 至 20271。内层损失网格每折 8,192 组，使用已拟合树的前缀预测各候选树数，核对原轨迹分数。优化器每次只能查看提议组合对应的内层得分，按其各自获选配置重拟合外层。7 种算法 × 2 个模型 × 16 套划分 × 12 个种子共 2,688 次搜索。全网格另列，不按 240 组预算排名。优化器成绩为每种子合并折外预测后跨种子平均。
- 编号前缀共 10 个，作为来源代理。配对重采样使用固定折外预测，共抽 50,000 次。保留同一抽样单位的所有重复记录。另按工况和弹性模量重采样。95% 经验范围描述样本组成敏感性，不包含重新训练的变动。按粒径区间和同批同 E 数量分段是补充诊断，未参加选模。

## 查找数据

| 目的 | 文件 |
|---|---|
| 训练、固定测试与 40 次五折点指标 | [点指标](results/scores/point_metrics.csv) · [获选参数](results/scores/point_parameters.csv) · [折外明细](results/scores/point_cases.csv.gz) |
| 表 4、5、6 | [区间指标](results/scores/interval_metrics.csv) · [内层得分](results/scores/interval_inner.csv) · [逐条得分](results/scores/interval_cases.csv.gz) · [分位点](results/scores/interval_quantiles.csv.gz) |
| 优化器 | [汇总](results/scores/optimizer_metrics.csv) · [分种子](results/scores/optimizer_seed_metrics.csv) · [内层选参](results/scores/optimizer_winners.csv) |
| 误差稳定性 | [胜出次数](results/scores/wins.csv) · [点预测配对](results/scores/point_paired.csv) · [区间配对](results/scores/interval_paired.csv) |
| 超限概率、校准和方向 | [超限](results/scores/exceedance.csv) · [分档](results/scores/reliability.csv) · [分段覆盖](results/scores/interval_strata.csv) · [ICE](results/scores/ice_full.csv) · [外推](results/scores/transfer.csv) |
| 审计 | [点预测](results/scores/point_audit.csv) · [区间](results/scores/interval_audit.csv) · [RF 舍入](results/scores/rf_sensitivity.csv) |

CSV 中 `scope=all40` 是两套 20 次的合并，`cv3`、`cv20` 和 `fresh20` 是各自结果，`fixed` 需按 `role` 分训练和测试。目标 `typical`、`mean`、`event` 分别为典型值、工况实测均值、单次实测。区间文件中的 `rq` 是论文 POA-XGBoost 接残差分位数，`batch` 是第四轮融合点预测接残差分位数。配对 CSV 差值始终为 `method` 减 `control`。图 1、3 为便于阅读将点误差换算为对照减批量版。原始 CSV 保留 m，图中差值用 mm。

## 复核与复现

在解压后的 comparison_v4 目录中，只需要 Python、NumPy、pandas 即可核对主表。该脚本从逐行预测和 19 个分位点独立计算点指标、覆盖率、宽度、WIS、CRPS、Brier 及各优化器的种子结果，无需 GPU 或训练环境。

```bash
python recheck_scores.py
```

在原完整项目根目录，可使用以下命令。整个流程依赖既有 `data/`、`retrain/`、`src/`、`poa_typical/` 和 `poa_refine/` 及相应历史结果。PDF 和 Excel 外部复算使用 LibreOffice、Poppler 及中文字体。压缩包包含结果、逐条明细和本轮代码，独立复算可直接运行，重新训练需要完整项目。

```bash
bash comparison_v4/run.sh verify
bash comparison_v4/run.sh report
bash comparison_v4/run.sh all
```

`verify` 只核对分数。`report` 从现有汇总表重建图表及文稿并核验。`all` 按阶段补齐缺失计算、搜索与重拟合，跳过已有检查点。可用 `WORKERS` 设置每阶段进程数，`BLAST_GPU` 可指定卡号或 cpu。自动选卡优先空闲的 5 号。文件保存在本目录。原始数据和预先确定的设计文件摘要保存在 `results/design.sha256`。大型搜索记录保留在服务器的 results/point、interval、grid 和 optimizer 目录。

本轮新增 BPNN 有 184 折在 7 号 RTX 5090 完成。其余一折 fresh_15_0 的 GPU 与 CPU 复算最大差为 1.0950 × 10⁻⁷ m，超过原阈值，按相同搜索空间在 CPU 重跑，复算差为零。树模型按 CPU 多进程运行。5 号卡完成正式配对重采样，6 号卡提前算出的消融子集结果一致。

RF 采用相同训练标签时可以复现。以数值等价的顺序重新计算标签，最大差 4.45 × 10⁻¹⁶ m 以内，也可能改变树分裂的并列选择。固定超参重拟合后，合并 RMSE 从 0.061083 m 变为 0.061133 m，最大单条差为 0.10185 m。默认 XGBoost 的历史 CSV 使用单精度最短十进制输出，核验时同时检查原始单精度值和十进制表示。中断任务仅续跑缺失折，保留排错日志。所有完整性检查使用最终逐折文件。
