# 爆破块度 X50 第二轮重训　结果与预测包

[六页简报](retrain/results/X50重训简报.pdf) · [逐次结果与计分公式](retrain/results/X50重训结果.xlsx) · [实验报告](retrain/实验报告.md) · [调整表说明](retrain/processed/adjusted_only/README.md) · [预测与轻量重训](retrain/README.md)

默认模型 point 面向实测均值。consensus 面向经过平滑的典型值。两者的分数不可互换。原始实测和修改后的建模数据分开保存。固定留出仅为历史回放。

在本目录、Python 3.12 环境中执行以下命令。

    python -m pip install -r retrain/requirements-predict.txt
    python -m retrain.sanity
    python -m retrain.forecast examples/inputs.csv --model compare -o predictions.csv

本包提供完整部署模型、历史回放、调整表和九种固定方案的轻量重训。完整粒子群、TPE 和内外层搜索代码及缓存保存在研究与复现包。
