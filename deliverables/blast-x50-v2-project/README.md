# 爆破块度 X50 第二轮重训　研究与复现包

[六页简报](retrain/results/X50重训简报.pdf) · [逐次结果与计分公式](retrain/results/X50重训结果.xlsx) · [实验报告](retrain/实验报告.md) · [调整表说明](retrain/processed/adjusted_only/README.md) · [预测与轻量重训](retrain/README.md)

默认模型 point 面向实测均值。consensus 面向经过平滑的典型值。两者的分数不可互换。原始实测和修改后的建模数据分开保存。固定留出仅为历史回放。

在本目录、Python 3.12 环境中执行以下命令。

    python -m pip install -r retrain/requirements-predict.txt
    python -m retrain.sanity
    python -m retrain.forecast examples/inputs.csv --model compare -o predictions.csv

完整研究环境使用 retrain/requirements.txt。各阶段依赖及运行顺序见 retrain/run.sh。执行以下命令检查结果或在一个尚未创建的目录中从头复现。出图需要中文字体。

    python -m pip install -r retrain/requirements.txt
    bash retrain/run.sh verify
    bash retrain/run.sh fresh ../x50-reproduced

[论文原件](基于先验约束的XGBoost爆破块度预测与区间预测.pdf) · [论文方法概述](论文方法总结.md) · [实验过程](retrain/方案.md)
