# 爆破块度 X50 确定值预测

## 当前选定方案　V5 改进鹈鹕优化算法（POA-diverse）

[完整研究目录](deliverables/blast-x50-v5-project/) · [轻量预测目录](deliverables/blast-x50-v5-predict/) · [研究目录校验清单](deliverables/blast-x50-v5-project/MANIFEST.sha256) · [两页报告 PDF](poa_diverse/results/X50改进POA实验存档.pdf) · [可编辑 Word](poa_diverse/results/X50改进POA实验存档.docx) · [Excel 复核表](poa_diverse/results/X50改进POA复核表.xlsx) · [实验与复现](poa_diverse/README.md) · [预测说明](poa_diverse/预测说明.md)

采用改进 POA 为方案二批量融合模型中的先验约束 XGBoost 选参，区间模型采用 TPE 与 RQ-LightGBM。40 次分组五折合并后，典型值 RMSE 为 0.052357 m，MAE 为 0.034696 m，R² 为 0.90966。相同点预测对单次实测的 R² 为 0.80830。固定划分训练和留出典型值 R² 分别为 0.98971、0.97251，仅供历史回放。

选定版相对原版同结构模型的典型值折外 RMSE 高约 0.022 mm。[原版对比实验](comparison_v4/X50对比实验成果/)保留原始署名与成绩。新版本使用独立入口，以下各轮原有命令和数据继续保留。

```bash
source env.sh
python -m poa_diverse.check
python -m poa_diverse.predict poa_diverse/examples/fixed_test.csv v5_replay.csv --stage fixed --details
```

预测新工况时将示例换成自己的 CSV，省略 `--stage fixed` 即加载 98 组全量版。实际批次应预先确定，同一批内相同 E 的其他工况会影响预测。

## 从 GitHub 获取项目

[五轮研究与预测文件夹](deliverables/)均可直接浏览。当前版本只需普通 Git，无需安装 Git LFS。首次获取时可以只克隆最新版本。

```bash
git clone --depth 1 https://github.com/Friday770/Predict.git
cd Predict
python3 deliverables/verify.py
```

已有本地仓库时，在仓库根目录运行 `git pull --ff-only`。如之前只检出了部分目录，先确认所需目录在检出范围内。

只做预测时，进入 [V5 轻量预测目录](deliverables/blast-x50-v5-predict/)，按[预测说明](deliverables/blast-x50-v5-predict/poa_diverse/预测说明.md)安装依赖和自检。需要复现实验时，使用 [V5 研究目录](deliverables/blast-x50-v5-project/)。每个目录都能独立复制，保留其中的相对路径即可。

## 第四轮　方案二的批量典型值与轻度处理单行模型

[10 页实验报告](poa_refine/results/X50典型值预测与复核.pdf) · [可编辑 Word](poa_refine/results/X50典型值预测与复核.docx) · [Excel 复核表](poa_refine/results/X50典型值实验复核表.xlsx) · [98 组处理表](poa_refine/results/limited/full_train_98.csv) · [110 行处理记录](poa_refine/results/limited/full_observations_110.csv) · [运行与复现](poa_refine/README.md) · [预测说明](poa_refine/预测说明.md)

[轻量预测目录](deliverables/blast-x50-v4-predict/) · [精简数据目录](deliverables/v4-data/) · [单目标训练表使用说明](deliverables/v4-data/README.md) · [完整研究目录](deliverables/blast-x50-v4-project/) · [研究目录校验清单](deliverables/blast-x50-v4-project/MANIFEST.sha256) · [重复实测调整检验](repeat_check/README.md)

按原方案二的典型值评分，批量版 `batch` 的固定训练 R² 为 0.9897，固定测试 0.9726，三次分组五折 0.9091，两套 20 次五折为 0.9144 和 0.9052。它在 POA-XGBoost 上加入局部回归和同批预测处理。整体不保证单调性，固定测试用于历史回放。两套 20 次五折对单次实测的 R² 为 0.8092 和 0.8076。按 E 整组留出时模型外推较差。

轻度版 `lightmat` 将训练和评分值相对工况均值的改动限制在 0.03/√n m 内，独立按行预测，对轻度处理值的两套 20 次五折 R² 为 0.8689 和 0.8647。原始观测保留。各轮结果和对应命令如下，根目录 `predict.py` 仍为第一轮入口。

在项目根目录执行以下命令可回放第四轮的历史测试。新工况请省略 `--stage fixed`。

```bash
source env.sh
python -m poa_refine.predict poa_refine/examples/fixed_test.csv batch_replay.csv --stage fixed --method batch
python -m poa_refine.moderate poa_refine/examples/fixed_test.csv light_replay.csv --stage fixed --single-only
```

## 第三轮　方案二典型值与论文两阶段模型

[12 页实验报告](poa_typical/results/X50典型值两阶段实验报告.pdf) · [可编辑 Word](poa_typical/results/X50典型值两阶段实验报告.docx) · [Excel 复核表](poa_typical/results/X50论文方法实验复核.xlsx) · [处理后数据](poa_typical/results/adjusted/) · [运行与复现](poa_typical/README.md) · [离线预测](poa_typical/预测说明.md)

[轻量预测目录](deliverables/blast-x50-v3-predict/) · [完整研究目录](deliverables/blast-x50-v3-project/) · [研究目录校验清单](deliverables/blast-x50-v3-project/MANIFEST.sha256)

论文的 POA 寻优单调 XGBoost，第二阶段用 TPE 寻优 RQ-LightGBM。主模型预测批内典型值时，固定训练 R² 为 0.9893，固定测试为 0.9518，三次分组五折为 0.8796，20 次分组五折为 0.8882。同一三次五折点预测与原始单次实测比较时 R² 为 0.7872。固定划分为历史回放。第三轮请用 `python -m poa_typical.predict poa_typical/examples/example.csv prediction_v3.csv`，默认加载 98 组全量版。下文两轮版本保留各自入口。

## 第二轮　降低标签离散度并重训

[六页简报](retrain/results/X50重训简报.pdf) · [Excel 复核表](retrain/results/X50重训结果.xlsx) · [修改版数据](retrain/processed/adjusted_only/README.md) · [逐条改动](retrain/processed/changes_110.csv) · [实验报告](retrain/实验报告.md) · [预测与快速重训](retrain/README.md)

[结果与预测目录](deliverables/blast-x50-v2-predict/) · [研究与复现目录](deliverables/blast-x50-v2-project/) · [研究目录校验清单](deliverables/blast-x50-v2-project/MANIFEST.sha256)

新版默认使用 `point` 预测原始工况均值，20 次五折 R² 为 0.8498。降离散后的 `consensus` 在按 E 均衡三折上预测平滑典型值时 R² 为 0.9262，同一预测对原工况均值为 0.8244。新版命令为 `python -m retrain.forecast examples/inputs.csv --model compare -o comparison_v2.csv`。下文及根目录 `predict.py` 保留第一轮设置。

## 第一轮　原始实测与预测基准

[轻量预测目录](deliverables/blast-x50-predict/) · [完整研究目录](deliverables/blast-x50-project/)

输入 7 项现场参数，输出 50% 通过粒径 X50，单位为米。已有训练好的模型，可直接离线预测。原始 [blast.csv](blast.csv) 的 110 条实测全部保留，按输入完全相同的记录形成 98 个工况。

[六页简报 PDF](results/X50实验简报.pdf) · [可编辑 Word](results/X50实验简报.docx) · [Excel 逐条复核](results/爆破块度实验结果.xlsx) · [实验报告](实验报告.md) · [图表 PDF](results/figures/figures.pdf) · [论文方法总结](论文方法总结.md)

## 如何选择

若要在这批数据相近的工况上试用低误差的研究方案，建议先用 `--model material`。它把 XGBoost、局部回归与相同 E、Xb 工况的回归结果合并。**二十次十折，RMSE 0.07363 m、MAE 0.04606 m、R² 0.8511**。估计同一来源的读数略有波动时可比较 `--model continuous`。两者均为查看固定留出之后开发的候选。默认命令继续使用留出前选定的 `local`。

| 使用场景 | 命令选项 | 评估依据 | RMSE (m) | MAE (m) | R² |
|---|---|---|---:|---:|---:|
| 已有相近工况，日常点预测 | `--model local`，默认 | 正式五次五折，98 组 | 0.08193 | 0.04865 | 0.8157 |
| 需要 Pf、Xb 单调响应 | `--model xgb` | 正式五次五折，98 组 | 0.08684 | 0.05440 | 0.7929 |
| 相似来源，优先降低预测误差 | `--model material` | 探索性二十次五折，98 组 | 0.07425 | 0.04685 | 0.8486 |
| E 或 Xb 的测量值有小幅波动 | `--model continuous` | 探索性二十次五折，98 组 | 0.07428 | 0.04695 | 0.8485 |
| 对照去掉正则项的效果 | `--model free_grid` | 探索性二十次五折，98 组 | 0.07420 | 0.04685 | 0.8488 |
| 比较融合方案 | `--model equal` | 探索性二十次五折，98 组 | 0.07686 | 0.04775 | 0.8378 |
| 比较强制单调的融合方案 | `--model monotone` | 探索性二十次五折，98 组 | 0.08249 | 0.05012 | 0.8131 |

预先固定的 78 组训练、20 组测试中，单调 XGBoost 的 **R² 为 0.9028，RMSE 为 0.05066 m，MAE 为 0.03998 m**。PSO 局部回归在同一次留出中为 0.7411、0.08268 m、0.04168 m。小测试集对样本构成敏感。探索方案在看到此次留出后提出，未获得新的独立测试。

**新矿山或新弹性模量需先校准。** 按弹性模量整组留出，PSO 局部回归 R² 只有 0.1947，正则校准只有 0.0735。原表中仅有 5 个工况的 X50 大于 0.70 m，正则校准在这一段平均低估约 0.152 m。日常预测分数不可直接外推到陌生地质条件。所有输出都是点估计，不提供安全界限。

## 直接预测

在本项目根目录执行。预测不占用显卡，也不下载模型。

```bash
source env.sh
python predict.py examples/inputs.csv --model material -o predictions.csv
python predict.py examples/inputs.csv --model continuous -o predictions_smooth.csv
python predict.py examples/inputs.csv --model free_grid -o predictions_free.csv
python predict.py examples/inputs.csv --model xgb -o predictions_xgb.csv
python predict.py examples/inputs.csv --model all -o comparison.csv
```

在新机器上进入预测目录，在 Python 3.12 环境执行 `python -m pip install -r requirements-inference.txt`。仅运行默认模型时只需 NumPy。另见[离线预测说明](预测说明.md)。

输入文件为 UTF-8 CSV，表头参见 [examples/inputs.csv](examples/inputs.csv)。列顺序自由，可有额外列。样本编号可省略。七个数值必须为有限正数。示例的四条假设输入只用于测试接口，未用于训练或计分。

| 字段 | 含义 | 单位 | 训练范围 |
|---|---|---|---|
| `s_b` | 孔距 / 抵抗线 | 无量纲 | 1.00～1.75 |
| `h_b` | 台阶高度 / 抵抗线 | 无量纲 | 1.33～6.82 |
| `b_d` | 抵抗线 / 炮孔直径 | 无量纲 | 17.98～39.47 |
| `t_b` | 填塞长度 / 抵抗线 | 无量纲 | 0.50～4.67 |
| `pf` | 炸药单耗 | kg/m³ | 0.22～1.26 |
| `x_b` | 原岩块度 | m | 0.02～2.35 |
| `e_gpa` | 岩石弹性模量 | GPa | 9.57～60.00 |

单模型预测列名为 `x50_pred_m`，多模型为 `x50_模型名_m`。请查看 `domain_note`，它会标记相同训练输入、单项超范围、未见或样本较少的 E、局部趋势外推。校准模型还会提示相同 E、Xb 的训练支持不足。无提示也不能保证联合工况有足够数据。训练集中只有 9 个 E 水平。不要为了消除提示把实测 E 改成最近的已知值。

### E 和 Xb 的记录精度

预测接口兼容原表两位小数与其单精度存储形式，避免把浮点尾差误判为新工况。实际读数相差 0.01 GPa 仍会被区分。`local` 按 E 是否一致调整相似度，`xgb` 也可能跨过树的分裂点，两者对 E 的细微变化都比较敏感。

`material` 对 E 与 Xb 是否完全相同很敏感。二十次五折的测试输入中，E 各增减 0.01 GPa 时，预测的平均绝对变化为 69.99 mm，用 `continuous` 可降至 0.11 mm。Xb 各增减 0.01 m 时，对应变化从 8.58 mm 降到 2.42 mm。这些衡量读数敏感性，未给假设输入添加标签。[完整比较](results/exploratory/iteration2/material/stability.csv)

如果只想检查等权组合对 E 波动的响应，可用 `--model smooth` 对照等权组合。它在已知 E 附近对预测值作平滑过渡。对比 [输出示例](examples/outputs.csv) 的 case_01 和 case_04。平滑只改善小幅变化时的稳定性，没有提高对新来源的预测能力。见[输入敏感性](results/exploratory/input_stability/sensitivity.csv)和[原始读数下的指标](results/exploratory/input_stability/metrics.csv)。

可用 Python 接口复用已加载的模型。

```python
from predict import BlastPredictor

m = BlastPredictor()
x = [[1.21, 3.6, 22.47, 1.25, 0.75, 1.10, 16.9]]
print(m.predict(x, "material")[0])
print(m.forecast(x, "all"))
print(list(m.checks(x, "material")))
```

## 如何复核

```bash
source env.sh
python predict.py examples/heldout_inputs.csv --stage heldout --model all -o replay.csv
bash run.sh verify
```

`heldout` 仅读取 78 组模型。对照 [20 组实测与预测](results/evaluation/heldout/predictions.csv)。默认 `final` 使用全部 98 组重训后的模型，在原数据上运行它不能检验泛化精度。完整自检用 scikit-learn 复算指标，检查哈希、分折、重复观测、搜索轨迹和预测接口。结果保存在 [verification_full.json](results/summary/verification_full.json)。

## 补充现场数据

将新增实测按 [calibration_template.csv](examples/calibration_template.csv) 填写，单位与上表一致，新增 `sample_id` 必须唯一，实测目标为 `x50_m`。文件仅放准备加入训练的记录。另留一批未参与校准的现场工况作检验。

```bash
bash run.sh calibrate new_observations.csv site_models/v1
source env.sh
python predict.py new_inputs.csv --model-dir site_models/v1 --model all -o site_predictions.csv
```

每次以原 110 条记录和本次提供的全部新增实测重新分组拟合，请给新版本指定未占用目录。追加更多数据时，传入历次新增记录的合集。新目录包含合并记录、组均值、模型和来源校验信息，支持 `local`、`xgb`、`equal`、`monotone`、`smooth`、`material`、`free_grid`、`continuous`。原始预测器及冻结成绩保留不变，校准模型没有现成验证分数。

### 检验未参与训练的新批次

按相同的模板另建 `test_observations.csv`，下列命令只作预测与评分。第一条检验全量模型，第二条把它和校准后的现场模型放在同一批新工况上比较。两个输出目录均须事先不存在。

```bash
bash run.sh validate test_observations.csv site_results/base
bash run.sh validate test_observations.csv site_results/v1 --model-dir site_models/v1
```

优先查看 `scores.csv` 中 `scope=new`、`unit=condition` 的记录。只要任一模型见过相同输入，就归为 `seen` 另计。单次实测看 `unit=event`。缺少目标方差时 R² 留空。已参与训练的样本编号会被拒绝。另有逐行实测、工况汇总和版本校验记录。应按矿山和日期核实独立性，改编号不能产生独立样本。

复核固定留出也能使用同一入口，可在项目中直接运行以下命令。

```bash
bash run.sh validate results/evaluation/heldout/raw_predictions.csv site_results/replay --stage heldout
```

## 实验复现

服务器已有本地 `.venv`。从完整项目包安装时推荐 Python 3.12，先创建本地虚拟环境。带 CUDA 的本次实测环境为 PyTorch 2.11.0+cu128 与 RTX 5090。

```bash
python3.12 -m venv .venv
source env.sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

无 GPU 的环境可改用 PyTorch 官方 CPU 软件源。出图需要中文字体，本机使用 Droid Sans Fallback 和 Noto Sans CJK SC。生成可编辑简报需要 python-docx，从 Word 导出 PDF 还需本机 LibreOffice。详见 [requirements.txt](requirements.txt)。

| 命令 | 功能 |
|---|---|
| `bash run.sh quick` | 从原始数据重建分组，训练正式模型，重算材料校准参数，运行五次五折、留一、相近与前缀留出、200 次重划分，复核结果 |
| `bash run.sh research` | 仅用 78 个开发工况做多算法搜索、GPU 神经网络和消融 |
| `bash run.sh compare` | 在固定外层划分上重建常规算法、神经网络与距离回归对照 |
| `BLAST_WORKERS=28 bash run.sh grid` | 表 2 全网格、5 种优化器、12 个种子及逐折外层比较 |
| `bash run.sh iterate` | 融合模型和带早停的遗传搜索，每折只依据内层评分更新参数 |
| `bash run.sh explore` | 迭代、单调性、少样本校准、来源外推、输入敏感性和训练规模实验 |
| `BLAST_WORKERS=24 bash run.sh refine` | 追加比较随机森林、分层高斯过程与 NSGA-II、材料校准、跨 E 外推、趋势与补录策略。依赖前述 `explore` 的输出，完整包已包含 |
| `bash run.sh report` | 重算汇总表、示例、测速、图表、工作簿和简报，执行完整自检 |
| `bash run.sh all` | 顺序执行完整流程，耗时较长，包含需要 CUDA 的开发对照 |

- 自动选卡会连续采样 5 次，优先选有余量的 5 号卡。没有空闲卡时，正式流程可回退 CPU。可指定 `BLAST_GPU=7` 或 `BLAST_GPU=cpu`，开发网络对照需要 CUDA。XGBoost 小表搜索使用单线程模型和多进程 CPU 并行。分层高斯过程支持自动分成两张空闲卡并行，指定显卡时只用指定卡。默认并行数为 12，可用 `BLAST_WORKERS` 调整主要搜索任务。
- 训练和汇总命令会重新生成模型或结果，复现实验建议在完整包的副本中运行。固定数据和方案由 [locked.sha256](data/locked.sha256) 核验。各阶段分开记录日志到 `logs/`。未注册后台服务或周期任务。
- `refine` 会在训练折内更新候选，重新计算对照和校准结果。已有网格分片、搜索轨迹、模型对照与外层任务将被复用。算法修改后应在副本中使用干净的对应缓存，避免沿用旧实验。历史 `results/dev/` 和 `results/pilot/` 属开发数据。完整流程保留有界搜索预算，重跑不会不断挑选测试划分。
- 可选 TabICLv2 对照使用 `tabicl==2.2.1` 和本地权重，默认关闭。权重来源为 [TabICL 回归模型](https://huggingface.co/jingang/TabICL/blob/main/tabicl-regressor-v2-20260212.ckpt)，SHA-256 在 [screen_tabicl.py](src/screen_tabicl.py) 中。放在 `.cache/tabicl.ckpt` 后可用 `BLAST_TABICL=1 bash run.sh research`。不影响正式训练或预测。

## 资料目录

- [原论文](基于先验约束的XGBoost爆破块度预测与区间预测.pdf) 与 [方法摘要](论文方法总结.md)
- [逐条处理记录](data/records.csv)、[工况表](data/groups.csv)、[重复记录](data/duplicates.csv)、[相近工况](data/near_pairs.csv)、[固定划分](data/splits.csv)
- [评估方案](data/protocol.md)、[模型选择记录](data/selection.md)、[后续探索说明](data/exploration.md)
- [主结果](results/summary/scores.csv)、[工况折外预测](results/evaluation/nested/predictions.csv)、[逐条实测折外预测](results/evaluation/nested/raw_predictions.csv)
- [优化器效率](results/paper_grid/efficiency.csv)、[寻优外层指标](results/paper_grid/metrics.csv)、[训练规模](results/exploratory/size/metrics.csv)、[少样本校准](results/exploratory/calibration/metrics.csv)
- [材料校准协议](data/iteration2.md)、[全部验证方式](results/exploratory/iteration2/material/metrics.csv)、[探索性逐组预测](results/exploratory/iteration2/material/predictions.csv)、[配对重采样](results/exploratory/iteration2/material/paired.csv)
- [本地补录策略](data/support_study.md)、[96 组回放](results/exploratory/iteration2/support/metrics.csv)、[新 E 外推](results/exploratory/iteration2/domain/metrics.csv)、[趋势对照](results/exploratory/iteration2/trend/metrics.csv)
