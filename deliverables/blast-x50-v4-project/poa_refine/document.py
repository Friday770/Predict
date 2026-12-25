"""Render the fourth-round X50 report from the scored predictions and audit tables."""

import poa_typical.document as layout
from poa_typical.base import config
from poa_typical.document import f, pc, trip

from .base import HERE, OUT
from .display import BOOK, METHODS, NAME, interval, point, read

TITLE = "爆破块度 X50 的典型值预测与复核"
Q = ["RMSE (m)", "MAE (m)", "R²"]
STAGES = [
    ("fixed", "train", "固定训练"),
    ("fixed", "test", "固定测试"),
    ("cv3", "test", "三次分组五折"),
    ("cv20", "test", "原 20 次五折"),
    ("fresh20", "test", "新增 20 次五折"),
]
FULL = "results/"


def row(path, **keywords):
    df = read(path)
    for k, v in keywords.items():
        df = df[df[k].eq(v)]
    assert len(df) == 1, (path, keywords, len(df))
    return df.iloc[0]


def sel(condition):
    return read("limited/full_train_98.csv").set_index("members").loc[condition]


class Report(layout.Report):
    def __init__(self):
        super().__init__()
        self.parts = [
            "# " + TITLE + "\n",
            (
                f"[PDF]({FULL}{NAME}.pdf) · [可编辑 Word]({FULL}{NAME}.docx) · [复核表]({FULL}{BOOK.name}) · "
                "[研究设计](方案.md) · [模型定型](定型.md) · [复现实验](README.md) · [预测说明](预测说明.md)\n"
            ),
        ]
        self.doc.core_properties.title = TITLE
        self.doc.core_properties.subject = (
            "方案二 · 第四轮。POA-XGBoost 与残差分位数区间"
        )
        self.doc.sections[0].header.paragraphs[0].runs[
            1
        ].text = "\t方案二   ·   第四轮实验与验证"

    def save(self):
        self.parts.extend(
            [
                "---\n",
                (
                    "[98 组标签](results/limited/full_train_98.csv) · [110 条对应关系](results/limited/full_observations_110.csv) · "
                    "[逐次预测](results/review/predictions.csv.gz) · [全部指标](results/review/metrics.csv) · "
                    "[区间评价](results/interval_summary.csv) · [图集](results/figures/X50-figures.pdf)\n"
                ),
                (
                    "[追加设计](追补.md) · [组内诊断](组内诊断.md) · [点预测参数](results/verified/point.csv) · "
                    "[直接限幅参数](results/verified/bounded.csv) · [训练标签核查](results/verified/targets.json)\n"
                ),
                (
                    "[轻度处理复核](轻度处理复核.md) · [轻度单行重训](轻度单行.md) · "
                    "[四种评分对照](results/lightmat/metrics.csv) · [轻度版参数](results/verified/lightmat.csv) · "
                    "[逐折明细](results/lightmat/predictions.csv.gz) · [配对复核](results/lightmat/paired.csv) · "
                    "[重复实测调整检验](../repeat_check/README.md)\n"
                ),
            ]
        )
        assert self.count == 10
        (HERE / "实验报告.md").write_text("\n".join(self.parts), encoding="utf-8")
        self.doc.save(OUT / (NAME + ".docx"))


def overview(r):
    r.page(TITLE)
    cv = point("cv3")
    ref = point("cv3", "poa")
    r.note(
        f"在相同的三次分组五折中，批量版将典型值 RMSE 从 {f(ref.rmse)} m 降至 {f(cv.rmse)} m，下降 {pc(1 - cv.rmse / ref.rmse)}。R² 从 {f(ref.r2, 4)} 提高至 {f(cv.r2, 4)}。"
    )
    r.p(
        "先把输入相同的实测归为一个工况，再估计同批次、同岩体弹性模量 E 条件下的代表粒径。本轮沿用方案二的评分定义，在训练端限制调整幅度，在预测端结合局部趋势与同批输入。"
    )
    r.h("批量版 batch 的训练与验证")
    rows = []
    for key, role, title in STAGES:
        b = point(key, role=role)
        rows.append([title, int(b.N), *trip(b), pc(b.within20), pc(b.within_5cm)])
    r.table(
        ["评价集合", "条目", "RMSE (m)", "MAE (m)", "R²", "±20% 内", "±5 cm 内"],
        rows,
        [3.7, 1.4, 2.7, 2.65, 1.85, 2.4, 2.45],
        (2, 3, 4),
    )
    r.small(
        "固定训练为样本内拟合。三次五折包含在原 20 次中。每轮有 98 个工况各留出一次，合并折外预测计分，1,960 条来自同一批 98 个工况。"
    )
    r.fig(
        "01-observed",
        "图 1　批量版点预测与评分典型值。各子图横纵坐标同尺度，虚线表示完全一致，橙色标记绝对误差至少 0.20 m 的预测。",
    )
    r.h("哪一组结果更适合引用")
    a = point("fixed")
    b = point("fixed", "mixed")
    r.p(
        f"固定测试有 20 个工况。相对于旧混合标签树，批量版的 RMSE 只下降 {f(1000 * (b.rmse - a.rmse), 3)} mm。用同配额的 200 次重划分检查这一分数的代表性，结果见第 5 页。"
    )
    r.note(
        f"固定测试 R² 为 {f(a.r2, 4)}，属于历史回放。两套 20 次五折的 R² 为 {f(point('cv20').r2, 4)} 和 {f(point('fresh20').r2, 4)}。同一预测直接对照单次实测时，分别为 {f(point('cv20', target='event').r2, 4)} 和 {f(point('fresh20', target='event').r2, 4)}。",
        True,
    )
    r.p(
        "若希望每个工况的训练值和评分参考相对实测均值最多变动 3 cm，请看第 10 页的轻度单行版。上表的典型值没有这一限制。"
    )


def labels(r):
    r.page("保留实测，区分两种限幅基准")
    d = read("limited/full_train_98.csv")
    dup = d[d.n > 1]
    r.p(
        f"七项输入完全相同的记录先取实测均值 y，重复数记为 n。110 条观测得到 98 个工况，其中 {len(dup)} 组有重复记录，{sum(dup.maximum > dup.minimum)} 组输出不同，最大极差 {f((dup.maximum - dup.minimum).max(), 2)} m。未删除任何实测，也未按误差大小改写读数。"
    )
    r.h("先划分，再在各子集内独立计算")
    r.p(
        "同 E 的每三个工况组成一组，均值截在该组合中位数 ±0.10 m 内。按其余六项原始输入的距离构造图拉普拉斯矩阵 L，求解 (I + 9L)z = 截尾值。每个工况对包含自身的所有结果取平均，记为 a。两组用二元组合，单组保留 y。"
    )
    r.p(
        "主版树用 h = a + 0.30 × clip(y − a, ±0.10/√n)。局部回归用 0.70a + 0.30y。直接限幅版两条分支都用 u = y + clip[0.70(a − y), ±0.03/√n]。clip 表示将差值限制在给定范围内。"
    )
    rows = []
    for label, name in [
        ("y", "实测均值 y"),
        ("typical", "评分典型值 a"),
        ("mild", "主版树标签 h"),
        ("aux_mixed", "主版局部标签"),
        ("u", "原均值限幅 u"),
    ]:
        z = row("limited/dispersion.csv", task="full", label=label)
        rows.append(
            [
                name,
                f(z.mean_change),
                f(z.max_change),
                f(z.within_e_sd),
                int(z.above_direct_limit),
            ]
        )
    r.table(
        [
            "全量 98 组",
            "平均改动 (m)",
            "最大改动 (m)",
            "同 E 标准差 (m)",
            "超出原均值限幅",
        ],
        rows,
        [3.7, 3.1, 3.1, 3.65, 3.65],
        (2, 4),
        font=9.0,
        line=15,
    )
    r.small(
        "改动为相对 y 的绝对差。同 E 标准差用各水平内离均差平方和除以 98 − 9 后开方。全量标签仅用于最后拟合，不能导回各验证折。"
    )
    r.fig(
        "02-labels",
        "图 2　全量数据中评分典型值相对实测均值变化较大的八组。各标记均可在复核表的“工况处理”页逐项追溯。",
        16.4,
    )
    v = row("dispersion.csv", scope="full_train", form="mild")
    x = sel("Db2")
    r.note(
        f"主版 h 距 a 平均 {f(1000 * v.extra_vs_typical_mean, 2)} mm，上限相对 a。Db2 的 y 为 {x.y:.2f} m，h 为 {x.mild:.5f} m，u 为 {x.u:.2f} m。只有 u 把相对实测均值的改动限制在 3 cm 以内，98 组中 {int(d.at_limit.sum())} 组达到各自上限。",
        True,
    )
    review = HERE.parent / "repeat_check" / "results" / "audit.json"
    if review.exists():
        check = config(review)
        assert check["advance"] == 0 and check["excluded_fixed"] == 20
        shifts = check["mean_abs_shift"]
        r.h("用重复实测的波动决定调整幅度")
        r.p(
            f"另在 78 个开发工况内做 20 次五折。把固定的 70% 改为训练折估计的方差比例，平均改动从 {100 * shifts['limited']:.2f} cm 降至 {100 * shifts['absolute']:.2f} cm（原尺度）或 {100 * shifts['relative']:.2f} cm（对数尺度）。三种模型结构的六项 RMSE 均未改善，保留原限幅方案。"
        )


def method(r):
    r.page("鹈鹕优化与两阶段预测")
    r.h("第一阶段　先验约束树与局部估计")
    r.p(
        "按论文使用 S/B、H/B、T/D、Pf、Xb、E 六个树输入，T/D = (T/B) × (B/D)。XGBoost 对炸药单耗 Pf 施加非增约束，对原岩块度 Xb 施加非减约束。局部回归仍使用原始七项输入。"
    )
    r.p(
        "在每个外层训练集内，鹈鹕优化算法 POA 用 12 个体交替做全局和局部搜索，重复提议不计入 240 组有效预算。每组参数在内部三次五折计算最终组合预测的折外 RMSE，取三次平均最小者。外层评分工况不参加选参。"
    )
    r.p(
        "批量版在有同 E 样本时，先取 10% 树预测与 90% 局部趋势预测。再对同批同 E 的预测值执行第 2 页的组合变换，只读取待预测输入。无同 E 支持时初值回退到树。"
    )
    r.small(
        "固定划分对六项标准化树输入做 Ward 层次聚类，按 9 个类别的规模分配 20 个测试名额，种子 42。三次五折的外层种子为 612071 至 612073，内层为 8040 至 8042。"
    )
    rows = []
    for stage, name in [("fixed", "78 组版"), ("full", "98 组版")]:
        g = config(OUT / "point/batch" / stage / "best.json")
        q = g["params"]
        rows.append(
            [
                name,
                g["step"],
                q["max_depth"],
                q["learning_rate"],
                q["min_child_weight"],
                q["reg_lambda"],
                q["reg_alpha"],
                q["gamma"],
                q["n_estimators"],
                f(g["objective"]),
            ]
        )
    r.table(
        [
            "模型",
            "最优步",
            "深度",
            "学习率",
            "子权重",
            "L2",
            "L1",
            "γ",
            "树数",
            "内层 RMSE",
        ],
        rows,
        [2.35, 1.8, 1.35, 1.7, 1.75, 1.35, 1.35, 1.15, 1.35, 2.65],
        (0,),
        font=8.7,
        line=15,
    )
    r.fig(
        "03-search",
        "图 3　78 组训练集上的寻优轨迹。散点是不同参数组合，折线是截至该步的最优值。两图分别以 RMSE 和加权区间得分 WIS 为目标。",
    )
    r.h("第二阶段　残差分位数与区间校准")
    r.p(
        "以典型值或单次实测减去点预测得到两种残差。分别用 LightGBM 拟合 19 个条件分位数，用 TPE 搜索 32 组不同组合，结合 8 个尺度系数按内层 WIS 择优。对分位数排序并校准宽度，限制粒径非负。"
    )
    a = config(OUT / "interval/batch/typical/fixed/best.json")
    b = config(OUT / "interval/batch/event/fixed/best.json")
    r.note(
        f"固定训练版的两种残差分布分别使用 {a['train_N']} 和 {b['train_N']} 条样本，最终尺度系数为 {a['parameters']['kappa']:.1f} 和 {b['parameters']['kappa']:.1f}。两者均选中无扰动。增强只作为训练端的候选，验证数据保持原样。"
    )
    r.small(
        "树模型采用 CPU 进程并行。局部参数筛选、克里金批量计算与配对重采样在空闲 GPU 上完成。POA 调整树参数，TPE 调整分位数模型，两者承担不同任务。"
    )


def directions(r):
    r.page("准确度与方向约束如何取舍")
    r.p(
        "批量版是本轮在开发集上确定的方案。为保持论文要求的方向，另保留 mono 和 guarded。下表以同一批典型值评分。右两列是 98 组全量版在其他输入与批次成员固定时，出现过反向响应的工况数。"
    )
    rows = []
    for m in ["mild", "mono", "flex", "guarded", "batch", "capmat"]:
        a, b = point("fixed", m), point("cv3", m)
        records = [
            row("ice.csv", stage="full", method=m, field=k) for k in ("pf", "x_b")
        ]
        rows.append(
            [
                m,
                METHODS[m],
                f(a.r2, 4),
                f(b.rmse),
                f(b.r2, 4),
                *(int(v.reversed) for v in records),
            ]
        )
    r.table(
        ["代码", "用途", "固定 R²", "五折 RMSE", "五折 R²", "Pf 反向", "Xb 反向"],
        rows,
        [2.2, 3.95, 2.15, 2.65, 2.2, 1.95, 2.05],
        (3, 4),
        font=8.8,
        left=(0, 1),
    )
    r.small(
        "五折为三次重复，RMSE 以 m 计。Pf 取 243 点、Xb 取 251 点，反向超过 10⁻⁷ m 才计数。mild 有 76 条 Pf 曲线完全平坦，方向约束允许没有响应。"
    )
    r.fig(
        "04-ice",
        "图 4　以 Db2 为例，每次只改变一个变量。橙色虚线表示该工况的原输入。批量版对 Pf 有反向响应，不能用该曲线解释单耗的因果作用。",
    )
    r.p(
        "mono 在局部回归中隔离 Pf、Xb 对权重的影响，再按负、正幂次还原。guarded 用 mono 计算当前行，其余成员用批量版的初值，采用等权边。其保证要求其他成员不变，合并重复行改变成员时需重查。"
    )
    r.h("逐步比较各组成部分")
    b = point("cv20")
    a = point("cv20", "pre_batch")
    c = point("cv20", "joint_local_batch")
    r.p(
        f"原 20 次五折中，批量变换使 RMSE 从 {f(a.rmse)} 降到 {f(b.rmse)} m。去掉有同 E 支持时的树分量后为 {f(c.rmse)} m，差别很小。树仍用于无同 E 支持时的初值。"
    )
    r.note(
        "选型时应明确方向要求。关注同批代表粒径可选 batch。需满足先验方向时，单行用 mono，同批用 guarded。仅要求沿用论文的单一树结构可用 mild。"
    )


def stability(r):
    r.page("重复划分后，提升能保持多少")
    rows = []
    for kind in [
        "poa",
        "mixed",
        "v2",
        "batch",
        "capmat",
        "joint_v2_material_raw",
        "equal",
        "kriging_half",
    ]:
        a = point("cv20", kind)
        b = point("fresh20", kind)
        rows.append(
            [
                METHODS[kind],
                f(point("fixed", kind).r2, 4),
                f(a.rmse),
                f(a.r2, 4),
                f(b.rmse),
                f(b.r2, 4),
            ]
        )
    r.table(
        ["方法", "固定 R²", "原组 RMSE", "原组 R²", "新增 RMSE", "新增 R²"],
        rows,
        [4.6, 2.25, 2.85, 2.2, 2.95, 2.25],
        (3, 4),
        font=8.9,
        line=15,
    )
    r.small(
        "原组与新增各含 20 次分组五折，RMSE 单位 m。论文 POA 树在本次典型值上重训。原均值材料回归另用固定参数树。等权组合与克里金属于追加对照，不能把最高值当作独立验证。"
    )
    r.fig(
        "05-repeats",
        "图 5　左图每点表示同一轮论文 POA 树与批量版的 RMSE 之差，正值代表批量版误差更小。右图为同配额重划分时批量版的典型值 R² 分布。",
    )
    r.h("同一轮配对比较")
    rows = []
    for scope, title in [("cv20", "原 20 次"), ("fresh20", "新增 20 次")]:
        for control in ["poa", "v2"]:
            a = row(
                "review/paired.csv",
                scope=scope,
                target="typical",
                unit="e_gpa",
                method="batch",
                control=control,
                metric="rmse",
            )
            b = row(
                "review/wins.csv",
                scope="cv" if scope == "cv20" else "fresh",
                target="typical",
                method="batch",
                reference=control,
                metric="rmse",
            )
            rows.append(
                [
                    title,
                    METHODS[control],
                    f"{int(b.wins)} / {int(b.n)}",
                    f(-a.delta * 1000, 2),
                    f"{-a.p975 * 1000:.2f} 至 {-a.p025 * 1000:.2f}",
                ]
            )
    r.table(
        ["五折系列", "对照", "胜出次数", "降低量 (mm)", "经验 95% 范围 (mm)"],
        rows,
        [2.9, 3.85, 2.55, 3.05, 4.85],
        font=8.8,
        line=14.8,
        left=(0, 1),
    )
    r.small(
        "降低量为对照减批量版。对 9 个 E 水平整组配对重采样 50,000 次，固定折外预测。相对第二轮局部融合的范围包含零。重采样未重新训练，也未消除方法开发偏差。"
    )
    bounds = [
        row(
            "review/paired.csv",
            scope=s,
            target="typical",
            unit="e_gpa",
            method="capmat",
            control="batch",
            metric="rmse",
        )
        for s in ("cv20", "fresh20")
    ]
    assert all(z.p025 < 0 < z.p975 for z in bounds)
    r.p(
        f"以实测均值为限幅基准的 capmat 在两组中比批量版的 RMSE 分别高 {1000 * bounds[0].delta:.2f} 和 {1000 * bounds[1].delta:.2f} mm。两组差异的经验范围都包含零，现有数据难以区分两者。"
    )
    w = row("review/ward.csv", target="typical", method="batch", metric="r2")
    r.note(
        f"按固定测试的 Ward 类别配额重新抽取 200 次，R² 中位数 {w['median']:.4f}，第 10 至 90 百分位为 {w.p10:.4f} 至 {w.p90:.4f}。只有 {int(w.as_good)} 次达到原固定测试的分数。",
        True,
    )


def support(r):
    r.page("同批输入与跨来源外推")
    r.h("同一工况，为什么换一批输入就会改变结果")
    a = row(
        "review/peers/scores.csv",
        method="batch",
        scope="cv20",
        target="typical",
        cohort=1,
    )
    b = row(
        "review/peers/scores.csv",
        method="batch",
        scope="cv20",
        target="typical",
        cohort=0,
    )
    c = row(
        "review/peers/scores.csv", method="batch", scope="cv20", target="y", cohort=0
    )
    r.p(
        f"固定外层模型和被评估行，在每批同 E 至少三组时枚举子批，每个焦点工况总权重相等。原 20 次中有 {int(a.focal):,} 条符合条件。由单独输入改为使用全部同伴，典型值 RMSE 从 {a.rmse:.5f} 降至 {b.rmse:.5f} m，对原工况均值却升至 {c.rmse:.5f} m。"
    )
    r.fig(
        "06-peers",
        "图 6　相同的折外工况在不同同伴数量下的误差。子批的评分典型值也随组成变化，原实测均值保持不变。单组时两个目标相同。",
    )
    z = row("review/peers/within_e.csv", scope="cv20", target="typical", method="batch")
    r.p(
        f"原 20 次中，典型值变异有 {pc(z.between_e_fraction)} 来自 E 水平之间。对参考和预测分别减去各 E 均值后，组内 R² 为 {f(z.within_e_centered_r2, 4)}。与仅用训练集中同 E 典型均值预测相比，批量版 MSE 仍降低 {pc(z.skill_vs_training_e_mean)}。去中心仅用于描述。"
    )
    r.h("额外的分组检验")
    rows = []
    for key, label in [
        ("balanced", "按 E 均衡三折"),
        ("near", "近似工况同折"),
        ("source", "编号前缀留一"),
        ("elastic", "整个 E 留一"),
    ]:
        d = point(key)
        e = point(key, "capmat")
        rows.append([label, int(d.N), *trip(d), f(e.r2, 4)])
    r.table(
        ["分组方式", "条目", "批量 RMSE", "批量 MAE", "批量 R²", "限幅材料 R²"],
        rows,
        [3.9, 1.7, 2.95, 2.75, 2.35, 3.5],
        (1,),
        font=8.95,
        line=15,
    )
    r.small(
        "误差单位 m。近似工况按七项输入中每项较大值与较小值之比不超过 1.05 连边，同一连通分量整组分配。编号的 10 个前缀仅作来源代理，不能认定为 10 个独立矿山。"
    )
    t = row("transfer/scores.csv", suite="elastic", method="prior6", target="typical")
    r.note(
        f"从未见过的 E 仍是主要风险。留 E 验证中，追加的跨 E 对数岭回归 R² 为 {t.r2:.4f}，仍明显偏低。仅有 9 个 E 水平，跨场地使用前需独立实测验证和校准。",
        True,
    )


def errors(r):
    r.page("哪些工况贡献了较大误差")
    details = read("review/predictions.csv.gz")
    tab = details[details.role.eq("test") & details.task.str.match("cv_0[0-2]_")]
    sub = tab[tab.members.isin(["Db2", "Db4"])].sort_values(["members", "repeat"])
    assert len(sub) == 6 and len(tab) == 294
    share = ((sub.batch - sub.typical) ** 2).sum() / (
        (tab.batch - tab.typical) ** 2
    ).sum()
    r.p(
        f"三次分组五折的 294 条工况预测中，Db2 和 Db4 共 6 条，贡献 {pc(share)} 的平方误差。这两组都只有一次实测，E 均为 9.57 GPa。保留它们参与训练和评分。下表逐折给出原始均值、对应的评分值和模型误差。"
    )
    rows = []
    for a in sub.itertuples(index=False):
        rows.append(
            [
                a.members,
                a.task,
                int(a.batch_E),
                f(a.y, 3),
                f(a.typical),
                f(a.batch),
                f"{a.batch - a.typical:+.5f}",
                f(a.capmat),
            ]
        )
    r.table(
        [
            "工况",
            "外折编号",
            "同 E 数",
            "均值 y",
            "评分值 a",
            "批量预测",
            "有符号误差",
            "限幅材料",
        ],
        rows,
        [1.55, 2.35, 1.7, 1.85, 2.3, 2.25, 2.65, 2.55],
        font=8.8,
        line=15,
        left=(0, 1),
    )
    r.small(
        "均值、评分值、预测和误差均以 m 计。误差等于批量预测减评分值，负值表示低估。同 E 数包括焦点工况。外折编号末两位分别为从 0 起算的重复次序和折号。"
    )
    r.fig(
        "07-errors",
        "图 7　原 20 次五折的前七个误差来源。左图为工况平方误差占比，右图为该工况 20 次参考与预测的范围和均值，橙色刻度为未平滑实测均值。",
        16.5,
    )
    r.h("如何处理这些记录")
    a = sel("Db2")
    b = sel("Db4")
    r.p(
        f"全量拟合时，Db2 的参考值为 {a.typical:.5f} m，Db4 为 {b.typical:.5f} m。直接限幅训练值分别为 {a.u:.2f} m 和 {b.u:.2f} m。外折评分每次按当时留出批次独立计算，所以不会固定为这些全量参考值。"
    )
    r.note(
        "优先复核原始记录、单位、测量批次和块度测量方法。在获得更正依据之前，不根据模型偏差删掉工况，也不把预测值写回实测列。",
        True,
    )


def uncertainty(r):
    r.page("典型值区间与单次实测区间")
    r.p(
        "对两个目标分别建模。80% 区间由第 10 和第 90 百分位围成，覆盖率为参考落在区间内的比例，宽度取上下界之差的平均值。相同目标下，WIS 综合考察漏覆盖和宽度，越小越好。"
    )
    rows = []
    for scope, lab in [
        ("fixed", "固定测试"),
        ("cv3", "三次五折"),
        ("cv20", "原 20 次"),
        ("fresh20", "新增 20 次"),
    ]:
        for target, title in [("typical", "典型值"), ("event", "单次实测")]:
            a = interval(scope, target)
            rows.append(
                [
                    lab,
                    title,
                    int(a.N),
                    pc(a.picp80),
                    f(a.mpiw80),
                    pc(a.picp95),
                    f(a.mpiw95),
                    f(a.wis),
                ]
            )
    r.table(
        [
            "批量版",
            "目标",
            "条目",
            "80% 覆盖",
            "80% 宽度",
            "95% 覆盖",
            "95% 宽度",
            "WIS",
        ],
        rows,
        [2.45, 2.35, 1.45, 2.2, 2.3, 2.15, 2.3, 1.95],
        (4, 6),
        font=8.7,
        line=14.8,
        left=(0, 1),
    )
    r.small(
        "宽度与 WIS 单位 m。实测按原始记录计分，重复工况的各次读数共享该工况的预测分布。区间针对观测结果，不能解释为模型参数的置信区间。"
    )
    r.fig(
        "08-coverage",
        "图 8　原 20 次五折。左侧虚线为理想覆盖率。橙线将典型值区间直接用于单次实测，明显低于标称值。右侧给出两种专用区间的平均宽度。",
        16.5,
    )
    t = interval("cv20", "typical_for_event")
    e = interval("cv20", "event")
    n = interval("fresh20", "typical_for_event")
    b = interval("fresh20", "event")
    r.note(
        f"如果直接把典型区间用在单次实测上，两组 80% 覆盖率只有 {pc(t.picp80)} 和 {pc(n.picp80)}。使用专门拟合的实测区间后分别为 {pc(e.picp80)} 和 {pc(b.picp80)}。"
    )
    v = interval("cv20", "typical", "capmat")
    w = interval("cv20", "event", "capmat")
    r.p(
        f"直接限幅材料版在原 20 次五折中，典型与实测的 80% 区间实际覆盖率为 {pc(v.picp80)} 和 {pc(w.picp80)}，平均宽度为 {v.mpiw80:.5f} 和 {w.mpiw80:.5f} m。3 cm 训练上限不约束区间宽度或预测误差。"
    )


def practical(r):
    r.page("实测复核与离线使用")
    r.h("批量版的同一组点预测，改用原始尺度计分")
    rows = []
    for scope, object_, title in [
        ("fixed", "mean", "测试工况均值"),
        ("fixed", "event", "测试单次实测"),
        ("cv3", "event", "三次五折实测"),
        ("cv20", "event", "原 20 次实测"),
        ("fresh20", "event", "新增 20 次实测"),
    ]:
        a = point(scope, target=object_)
        rows.append([title, int(a.N), *trip(a), pc(a.within_5cm)])
    r.table(
        ["评分对象", "条目", *Q, "±5 cm 内"],
        rows,
        [4.5, 1.7, 2.9, 2.8, 2.15, 3.1],
        (2,),
        font=9.1,
        line=15,
    )
    r.fig(
        "09-fixed",
        "图 9　历史测试的 20 个工况按评分典型值排列。绿色线段为典型值 80% 区间。橙色菱形为未平滑工况均值，同输入的单次读数另存于复核表。",
        16.4,
    )
    r.h("离线预测时的选择")
    a = row("inference_ms.csv", stage="full", method="batch", n=20, task="point")
    b = row(
        "inference_ms.csv",
        stage="full",
        method="batch",
        n=20,
        task="point_and_interval",
    )
    r.p(
        "新工况用 full，复核固定测试用 fixed。批次事先确定时选 batch，要求以实测均值为限幅基准时选 capmat。逐行独立调用可选 flex。需要保留论文方向时选 mono 或 guarded。使用前检查同 E 支持数、已见输入与越界提示。"
    )
    r.p(
        f"在本机已载入模型的 CPU 试算中，20 行批量点预测的中位耗时约 {a.median_ms:.2f} ms，含双区间为 {b.median_ms:.2f} ms。统计 {int(a.repeats)} 次，不含环境启动和读写文件。"
    )
    verified = [
        read(f"verified/{key}.csv")
        for key in ("point", "bounded", "lightmat", "interval", "bounded_interval")
    ]
    assert all(z.replayed.all() for z in verified)
    poa = sum(map(len, verified[:3]))
    tpe = sum(map(len, verified[3:]))
    m = max(z.max_refit_error.max() for z in verified)
    assert (poa, tpe) == (4754, 1454)
    r.small(
        f"本轮核对 {poa:,} 套 POA 与 {tpe:,} 套 TPE 轨迹，按获胜参数重拟合的最大数值差为 {m:.2e}。训练分割、处理记录、逐折预测、参数和代码随研究包保留。已有历史对照不重复计算预算。"
    )
    checks = [
        OUT / k / "summary.json"
        for k in ("rebuild", "rebuild_limited", "rebuild_light")
    ]
    if all(path.exists() for path in checks):
        rebuilds = [config(path) for path in checks]
        assert max(d["max_abs_error"] for d in rebuilds) < 1e-12
        counts = "、".join(f"{d['files']:,}" for d in rebuilds)
        r.small(
            f"另从空目录重训固定、全量和三次五折共 17 套核心划分。主版、直接限幅版及轻度单行版各核对 {counts} 个文件，忽略运行耗时后数值一致。"
        )
    r.note(
        "新增划分仍然使用同一批历史观测。开发时观察过这些工况，对照结果存在选型偏差。现场准确度需用事先锁定批次、从未参与方法开发的新记录评估。",
        True,
    )


def light(r):
    r.page("轻度处理后，单行预测表现如何")
    r.p(
        "这项追加试验把训练标签与评分参考统一为第 2 页的 u。每个工况从实测均值向典型值移动 70%，上限为 3/√n cm。训练、内层验证与外层评分各自在本子集中计算。"
    )
    r.p(
        "单行版 lightmat 用相同 E 与 Xb 的材料趋势、邻域均值和趋势、单调 XGBoost 加权预测。在各外层训练集内，POA 直接按轻度目标寻优。模型独立处理每行，整体没有单调保证。"
    )
    rows = []
    for key, role, title in STAGES:
        a = point(key, "lightmat", "light", role)
        b = point(key, "batch", "light", role)
        c = point(key, "lightorder", "light", role)
        rows.append([title, int(a.N), *trip(a), f(b.r2, 4), f(c.r2, 4)])
    r.table(
        [
            "同以 u 评分",
            "条目",
            "单行 RMSE",
            "单行 MAE",
            "单行 R²",
            "批量 R²",
            "方向组合 R²",
        ],
        rows,
        [3.45, 1.4, 2.9, 2.55, 2.25, 2.1, 2.7],
        (2, 3, 4),
        font=8.9,
        line=15,
    )
    r.small(
        "误差单位 m。批量列为原批量版 batch 改用 u 评分。方向组合 lightorder 在其他成员固定时保证当前行 Pf 非增、Xb 非减。两种补充模型仅提供点预测。"
    )
    r.fig(
        "10-light",
        "图 10　同一行内比较三个模型，数值越小越好。工况均值和单次实测直接取自原始记录。典型值与轻度处理值随评分批次变化。",
        16.6,
    )
    r.h("更换寻优目标的影响")
    z = [
        row(
            "lightmat/paired.csv",
            scope=s,
            target="light",
            unit="e_gpa",
            method="lightmat",
            control="pre_capmat",
            metric="rmse",
        )
        for s in ("cv20", "fresh20")
    ]
    assert all(d.p025 < 0 < d.p975 for d in z)
    r.p(
        f"与 capmat 做同批处理前的单行初值相比，直接按 u 寻优的 RMSE 变化为 {1000 * z[0].delta:+.2f} 和 {1000 * z[1].delta:+.2f} mm。按 E 整组重采样后两组范围都包含零，单独改变寻优目标没有显示稳定收益。"
    )
    vals = [point(scope, "v2_material_raw", "light") for scope in ("cv20", "fresh20")]
    r.p(
        f"用原实测均值训练的单行材料对照在两组的 R² 为 {vals[0].r2:.4f}、{vals[1].r2:.4f}，RMSE 略低于 lightmat，MAE 略高。它沿用固定树参数，说明训练标签处理和鹈鹕寻优的收益需分别考察。"
    )
    ev = [point(s, "lightmat", "event") for s in ("cv20", "fresh20")]
    r.p(
        f"同一单行版按未经处理的每次观测计分，原、新两组的 R² 为 {ev[0].r2:.4f}、{ev[1].r2:.4f}。若留出整个 E，按轻度值 u 计分的 R² 仅为 {point('elastic', 'lightmat', 'light').r2:.4f}。"
    )
    r.note(
        "预测批内典型值 a 时保留 batch。若关注轻度处理值 u 且每次只提交一行，可选 lightmat。评分批次内相同 E 只有一个工况时，u 等于实测均值。"
    )


def render():
    original = layout.FIG
    try:
        layout.FIG = OUT / "figures"
        r = Report()
        for section in (
            overview,
            labels,
            method,
            directions,
            stability,
            support,
            errors,
            uncertainty,
            practical,
            light,
        ):
            section(r)
        r.save()
        print("Saved", HERE / "实验报告.md", OUT / (NAME + ".docx"))
    finally:
        layout.FIG = original


if __name__ == "__main__":
    render()
