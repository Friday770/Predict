# X50 改进鹈鹕优化算法实验存档（V5）

[两页报告 PDF](results/X50改进POA实验存档.pdf) · [可编辑 Word](results/X50改进POA实验存档.docx) · [Excel 复核表](results/X50改进POA复核表.xlsx) · [Markdown 正文](实验存档.md) · [离线预测](预测说明.md) · [选定模型与参数](selection.json)

**选定方案为 POA-diverse 批量融合模型，预测方案二的批内典型值。** 默认入口 `python -m poa_diverse.predict`。新工况用全量版 `full`，原 78/20 划分的历史回放用 `fixed`。两个版本均有独立的点模型和两组残差分位数模型。原版 POA 结果及其他版本的入口保留。

| 评价范围 | 目标 | 条目 | RMSE (m) | MAE (m) | R² |
|---|---|---:|---:|---:|---:|
| 固定训练 | 典型值 | 78 | 0.017508 | 0.012083 | 0.98971 |
| 固定留出 | 典型值 | 20 | 0.025078 | 0.019144 | 0.97251 |
| 40 次分组五折 | 典型值 | 3920 | 0.052357 | 0.034696 | 0.90966 |
| 40 次分组五折 | 工况均值 | 3920 | 0.081962 | 0.053421 | 0.81551 |
| 40 次分组五折 | 单次实测 | 4400 | 0.080368 | 0.052872 | 0.80830 |

标称 80% 时，典型值区间覆盖率为 84.77%，平均宽度为 0.12845 m。单次实测区间覆盖率为 83.34%，平均宽度为 0.17086 m。固定留出曾用于开发，40 次五折反复使用同一批历史样本。实际部署前需用新场地观测验证，不能用这些覆盖率当作现场保证。

## 如何引用对比

- 本次主表固定使用原定种子 20260。改进 POA 的折外 RMSE 为 0.052357 m，原版同结构融合为 0.052334 m，差约 +0.022 mm。相对单独的原版 POA-XGBoost（0.060003 m）低 12.74%，差异包含局部回归与批内处理。原均值材料回归等强对照的误差更低。
- 早先的优化器对比仅覆盖固定划分和前三次五折。在前三次五折的 12 种子汇总中，改进 POA 的内层网格最优命中率为 65.00%，原版为 17.78%。两者的平均折外 RMSE 分别为 0.053225 m 和 0.053278 m。命中率只衡量有限候选网格中的搜索效果。
- [原第四轮对比实验目录](../comparison_v4/X50对比实验成果/)保留了原有的实验结果。其 40 次五折批量版采用原版 POA。新表中 `poa_diverse` 为选定模型，`original_batch` 为原版同结构对照，`poa` 为原版独立约束树。历史对照按划分、角色、工况编号合并，核对了 684 行点预测和 48 行区间指标。新表包含 49 个点预测方法或变体及 9 个区间方法或变体，消融固定本折已选参数。
- 仅对固定的折外预测按工况、来源编号前缀或 E 成组配对重采样，各 50,000 次。差值方向为选定版减对照。训练使用 72 个 CPU 进程，沿用单线程 CPU 树实现。5 号 RTX 5090 用于[配对重采样](results/scores/resample.json)。

## 方法与数据

1. [原始数据](../blast.csv)保留全部 110 行。按七项输入严格相等分成 98 组，先求工况均值，8 组有重复记录，其中 7 组输出不同。先按组划分，再在训练、验证、测试子集内分别构造批内典型值 a。同 E 工况最多三元组合，实测均值在组合中位数 ±0.10 m 内限幅，按输入相似度平滑，汇总包含本工况的组合。验证和测试响应仅参与评分。
2. 设工况均值为 y，重复次数为 n。局部分支使用 0.7a + 0.3y。树分支使用 a + 0.3 × clip(y − a, −0.10/√n, 0.10/√n)。限幅以典型值 a 为基准，全量标签禁止直接用于各折验证。可查看[逐条实测与处理](results/scores/observations.csv)、[98 组工况](results/scores/conditions.csv)、[8 组重复明细](results/scores/repeated_inputs.csv)和[每折处理与预测](results/scores/selected_train_test.csv.gz)。
3. 树使用六项输入，T/D = (T/B) × (B/D)，约束 Pf 非增、Xb 非减。按[事先记录的选定规则](选定方案.md)用 12 个体评估 240 种不同组合。重复提议时扰动前三名个体的一个参数，最多尝试 6 次，再用 Sobol 补点，保留原算法的随机补点机制。目标为内层三次五折的平均 RMSE。训练有同 E 支持时融合 10% 树和 90% 局部回归，未见 E 时以树回退。批内变换只读输入与预测值。融合整体不保证单调。
4. 第二阶段重训两类 RQ-LightGBM，每类 19 个分位点。使用 TPE 选 32 组不同候选，按内层 WIS 选定残差标准化、训练增强、收缩与尺度修正。增强只在训练子集使用。全量导出的两类区间模型均选中不增强。见[搜索空间](results/search.json)、[点模型参数](results/scores/point_parameters.csv)和[区间参数](results/scores/interval_parameters.csv)。
5. 外层种子为 612071 至 612090 和 732401 至 732420，内层为 8040、8041、8042。合并 200 个外折的预测后重算指标，前三次已包含在第一套 20 次中。重放所有 202 组点搜索和 404 组区间搜索，重拟合各折获选参数。固定划分与首 15 个外折的 3,840 个候选及 314 个留出预测均与旧版同种子改进 POA 记录一致。见[历史核对](results/scores/historical_match.csv)、[重拟合复核](results/verified.json)和[模型回读](results/model_reload.json)。

## 从研究目录复现

在仓库根目录或 V5 研究目录运行。使用独立研究目录时，Linux 下可先用 `sha256sum -c MANIFEST.sha256` 校验该目录的文件。原服务器运行 `source env.sh`，新环境推荐 Python 3.12 并安装 `python -m pip install -r requirements.txt`。只做预测时见[轻量说明](预测说明.md)。

```bash
source env.sh
sha256sum -c poa_diverse/results/frozen.sha256
python -m poa_diverse.check
python -m poa_diverse.recheck_scores
python -m poa_diverse.predict poa_diverse/examples/fixed_test.csv replay.csv --stage fixed --details
```

完整研究包提供[原文](../基于先验约束的XGBoost爆破块度预测与区间预测.pdf)和[论文方法摘要](../论文方法总结.md)。复核程序只需 NumPy 与 pandas 即可从点预测、分位点及原始观测重算主要指标。下列命令可在新目录重做选定版的完整搜索，逐项检查每套划分的 9 份搜索和预测文件。只重做两套导出模型时增加 `--keys fixed full`。

```bash
python -m poa_diverse.train --workers 12 --reproduce reproduced_v5
```

若需重建复核结果，请在研究目录的副本中执行下列命令。输出会刷新副本内的复核表、统计文件和报告，原目录可保留作比对。`verify` 重放每项优化器提议并重拟合获选模型。`score` 从存档的历史对照和新拟合预测构造对比表。`paired` 支持 GPU 或 CPU，报告生成 PDF 需 LibreOffice 和 Noto Sans CJK SC 字体。

```bash
python -m poa_diverse.verify --workers 12
python -m poa_diverse.reload
python -m poa_diverse.score
python -m poa_diverse.recheck_scores
python -m poa_diverse.paired
python -m poa_diverse.report
python -m poa_diverse.workbook
```

汇总见[点预测指标](results/scores/point_metrics.csv)和[区间指标](results/scores/interval_metrics.csv)。明细见[逐工况预测](results/scores/point_cases.csv.gz)、[逐工况分位点](results/scores/interval_quantiles.csv.gz)、[逐记录区间得分](results/scores/interval_cases.csv.gz)。全量拟合与固定版可在 [models](models/) 找到。历史依赖脚本保留原版本命名，V5 仅使用以上入口。
