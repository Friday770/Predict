# 爆破块度 X50　·　V5 改进鹈鹕优化算法（POA-diverse）

[两页实验报告](poa_diverse/results/X50改进POA实验存档.pdf) · [可编辑 Word](poa_diverse/results/X50改进POA实验存档.docx) · [Excel 复核表](poa_diverse/results/X50改进POA复核表.xlsx) · [实验与复现](poa_diverse/README.md)

当前方案为改进 POA 批量融合。原版 POA 的[历史对比存档](comparison_v4/X50对比实验成果/)保留了原有的实验结果，报告中的版本各自署名。

[预测说明](poa_diverse/预测说明.md) · [选定模型与参数](poa_diverse/selection.json)

新工况默认用 98 组全量拟合的 full。fixed 仅用于回放。使用前按实际计划确定批次。本包包含模型所需的历史工况输入与汇总标签。

在本文件所在目录执行，推荐 Python 3.12。

```bash
python -m pip install -r poa_diverse/requirements-inference.txt
python -m poa_diverse.check
python -m poa_diverse.predict poa_diverse/examples/fixed_test.csv fixed_replay.csv --stage fixed --details
```

Linux 可在运行前执行 `sha256sum -c MANIFEST.sha256` 核验全部文件。
