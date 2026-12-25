# X50 研究与预测文件夹

当前选用 **V5 改进 POA**。只做预测时，复制对应的预测文件夹，保留其内部目录结构。查看原始数据、训练过程和复核材料时，进入对应的研究文件夹。所有文件均随当前分支直接检出。

| 版本 | 研究文件夹 | 预测文件夹 |
| --- | --- | --- |
| V5 改进 POA 与两类区间 | [实验记录、报告与复现](blast-x50-v5-project/) | [点预测与区间预测](blast-x50-v5-predict/) |
| V4 批量典型值与轻度调整 | [研究与复现](blast-x50-v4-project/) | [离线预测](blast-x50-v4-predict/) |
| V3 论文两阶段模型 | [研究与复现](blast-x50-v3-project/) | [离线预测](blast-x50-v3-predict/) |
| V2 降离散处理与重训 | [研究与复现](blast-x50-v2-project/) | [预测与轻量重训](blast-x50-v2-predict/) |
| V1 实测值基准 | [研究与复现](blast-x50-project/) | [离线预测](blast-x50-predict/) |

另见 [V4 单目标训练表](v4-data/)、[原版对比实验](../comparison_v4/X50对比实验成果/)和 [V5 研究目录内的对比实验副本](blast-x50-v5-project/comparison_v4/X50对比实验成果/)。各版本使用的预测目标有差异，比较指标前请核对目标和划分。

## 校验与快速预测

在完整仓库根目录执行 `python3 deliverables/verify.py`，只需 Python 标准库。程序先核对[各目录清单的 SHA-256](MANIFEST.sha256)，再逐项核对清单列出的文件。仅复制了单个目录时，可在该目录执行 `sha256sum -c MANIFEST.sha256`。原版对比实验的清单名为 `delivery.sha256`。

以下命令从仓库根目录开始，推荐使用 Python 3.12。示例会检查固定划分和全量模型。

```bash
cd deliverables/blast-x50-v5-predict
python -m pip install -r poa_diverse/requirements-inference.txt
python -m poa_diverse.check
```

全部交付内容均可按目录浏览，无需 Git LFS。模型及程序读取的 `.npz` 数组和 `.csv.gz` 结果表保留原有数据格式。旧版交付校验记录保存在 [history](history/)。
