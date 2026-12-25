# 爆破块度 X50 第二轮重训

预测 50% 通过粒径 X50，单位为米。所有命令从项目或交付文件夹的根目录执行。原始 110 条实测按完全相同的七项输入合为 98 个工况。两类模型分别面向实测均值和平滑典型值。

| 目的 | 模型名 | 评价方式 | RMSE (m) | MAE (m) | R² |
|---|---|---|---:|---:|---:|
| 预测相似工况的实测均值 | `point`，默认 | 20 次五折 | 0.07396 | 0.04652 | 0.8498 |
| 只用温和调整的训练标签预测实测均值 | `lite` | 20 次五折 | 0.07398 | 0.04665 | 0.8497 |
| 预测平滑后的典型值 | `consensus` | 20 次按 E 均衡三折 | 0.04612 | 0.03263 | 0.9262 |
| 同一典型值预测改与实测均值比较 | `consensus` | 同上 | 0.07996 | 0.05197 | 0.8244 |

**用于新工况时先看 `point`。** 如果 E 和 Xb 只是同一材料的略有波动的读数，可再看 `continuous`。平滑版会削弱极端值。历史上实测均值超过 0.70 m 的 5 组在组合平均后全部低于 0.70 m。默认模型在这一段平均低估 0.154 m。对整组未见 E 的验证，默认模型 R² 仅 0.0674。遇到陌生材料需另用本地数据检验。所有结果均为历史内部验证，不能作为大块风险或安全保证。

## 直接运行

在原服务器项目中，先执行 `source env.sh`。在新机器上建议使用 Python 3.12 的新环境，安装 [预测依赖](requirements-predict.txt)。部署及轻量重训均使用 CPU。

```bash
python -m pip install -r retrain/requirements-predict.txt
python -m retrain.sanity
python -m retrain.forecast examples/inputs.csv -o prediction.csv
python -m retrain.forecast examples/inputs.csv --model compare -o comparison.csv
python -m retrain.forecast examples/inputs.csv --model consensus -o typical.csv
```

输入使用 UTF-8 CSV，参见 [四行假设输入](../examples/inputs.csv) 和 [输出示例](examples/comparison.csv)。列顺序自由，预测时 `sample_id` 可省略，额外列不参与预测。七个数值均需为有限正数。

| CSV 字段 | 含义 | 单位 | 历史范围 |
|---|---|---|---|
| `s_b` | 孔距 / 抵抗线 | 无量纲 | 1.00～1.75 |
| `h_b` | 台阶高度 / 抵抗线 | 无量纲 | 1.33～6.82 |
| `b_d` | 抵抗线 / 炮孔直径 | 无量纲 | 17.98～39.47 |
| `t_b` | 填塞长度 / 抵抗线 | 无量纲 | 0.50～4.67 |
| `pf` | 炸药单耗 | kg/m³ | 0.22～1.26 |
| `x_b` | 原岩块度 | m | 0.02～2.35 |
| `e_gpa` | 岩石弹性模量 | GPa | 9.57～60.00 |

输出的 `x50_模型名_m` 为预测粒径。`same_e_n` 与 `same_e_xb_n` 分别统计相同 E、相同 E 和 Xb 的训练工况数。`point_support_rmse_m` 是同 E 训练数据上经收缩的点预测历史误差，只作适用性提示，留空表示不适用或无此资料。`domain_note` 标记训练中已有相同输入、输入超出范围、缺少同类历史数据等情况。输出文件若存在会被重写，请使用新的文件名。

- `--model compare` 并列输出适用的 `point`、`bounded_xgb`、`xgb_mix`、`consensus`、`typical`。`--model all` 输出本阶段全部可选方案。`bounded_xgb` 使用限幅标签和论文中的单调方向。混合模型不保证全局单调。
- `--stage final` 默认为全部 98 组重训的模型。`--stage replay` 仅用固定 78 组，用于还原历史留出。`--stage A`、`B`、`C` 分别排除对应批次，适用于分批对照。每阶段的模型选项、目标和校验值见 `models/阶段/manifest.json`。
- 需要真正只用改后数据时，`lite` 使用温和处理版，`bounded_xgb` 使用限幅版，`consensus_only` 使用组合平均版。`point` 和 `consensus` 还分别保留 25% 与 30% 的原均值分支。

## 验证及轻量重训

带实测值的 CSV 使用 [九列模板](../examples/calibration_template.csv)，每条实测都要有唯一的 `sample_id` 和以米计的 `x50_m`。使用原始单次记录。不要输入全量平滑表，也不要给训练样本改名后当作新样本。

```bash
python -m retrain.validate retrain/examples/replay_events_21.csv replay_scores --stage replay
python -m retrain.refit retrain/examples/replay_train_89.csv refitted
python -m retrain.validate retrain/examples/replay_events_21.csv refit_scores --model-dir refitted
python -m retrain.forecast examples/inputs.csv --model-dir refitted --model compare -o refitted.csv
```

上面两次评分均还原 89 条训练、21 条测试实测，即 78/20 个工况。`xgb_mix` 对测试工况原始均值的 R² 为 0.9409。该留出已查看过，没有超过 0.70 m 的实测均值，同一模型 20 次五折为 0.8165。

`validate` 和 `refit` 的输出文件夹须为新路径。对未来一批实测，先用 `python -m retrain.validate new.csv new_scores` 评分，再决定是否并入训练。`scores.csv` 用 `new` 和 `seen` 分开统计新输入与见过的输入。`observed` 是工况均值，`event` 是逐次实测，`consensus` 是同一测试批另算的平滑参考。只有一个同 E 工况时，平滑参考退回该工况均值。目标没有方差时 R² 留空。

`python -m retrain.refit blast.csv fresh_model` 可从原始表重建九个固定模型。替换为包含新增记录的逐次实测表即可更新模型。命令在新目录保存 `conditions.csv`、`changes.csv` 和 `final/`，重新计算训练标签与历史误差，保留固定模型参数。`--model-dir fresh_model` 可直接调用。新增数据须单独评价，旧分数不能沿用。完整的多模型寻优和分折检验由研究包中的 `bash retrain/run.sh all` 执行。
