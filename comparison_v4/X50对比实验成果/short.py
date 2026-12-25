"""Compact paper-scale tables on the 3 repeated outer fivefold runs."""

from .common import HERE
from .display import (
    ABLATIONS,
    AUX,
    DIST,
    FORMS,
    MATCH,
    MODELS,
    NAMES,
    POINTS,
    STANDALONE,
    f,
    interval,
    pc,
    point,
    qtrip,
    trip,
)


def table(labels, rows):
    def line(items):
        return "| " + " | ".join(str(x) for x in items) + " |"

    return "\n".join(
        [
            line(labels),
            line(["---"] + ["---:"] * (len(labels) - 1)),
            *[line(row) for row in rows],
        ]
    )


def build():
    def p(name, scope="cv3", target="typical", role="test"):
        return point(name, scope, target, role, True)

    def q(name, target="typical"):
        return interval(name, "cv3", target, short=True)

    out = [
        "# X50 对比实验 · 三次分组五折",
        "原始 110 次实测合并成 98 个工况。固定划分训练 78 组、测试 20 组。三次五折每次按工况留出一遍，合并 294 条典型值预测、330 条单次实测预测。以下长度单位均为 m。固定划分仅供历史回放，训练与评分子集各自在本子集内构造典型值。",
    ]
    out += [
        "## 1　论文表 3 同方法对照",
        table(
            [
                "模型",
                "固定训练 R²",
                "固定测试 RMSE",
                "固定测试 MAE",
                "固定测试 R²",
                "五折 RMSE",
                "五折 MAE",
                "五折 R²",
            ],
            [
                [
                    MODELS[m],
                    f(p(m, "fixed", role="train").r2, 4),
                    *trip(p(m, "fixed")),
                    *trip(p(m)),
                ]
                for m in POINTS + STANDALONE
            ],
        ),
        "除默认 XGBoost 外，每套划分内各用 POA 搜索 240 组不同超参。后三行是独立 XGBoost 重新寻优后的消融。七输入和去 B/D 分别保留原始七项、去掉 B/D 并保留 T/B。论文模型按本项目的典型值重训，原文的工况均值成绩不能直接放入此表。",
    ]
    out += [
        "## 2　使用同批输入时的对照",
        "对各单行模型的折外预测施加与第四轮相同的同 E 批内变换，保持该模型已选参数。变换只读取同批输入和预测值。批量版还引入局部回归，并以内层最终输出寻优。",
        table(
            ["模型", "单行 RMSE", "单行 R²", "同批 RMSE", "同批 MAE", "同批 R²"],
            [
                [MODELS[m], f(p(m).rmse), f(p(m).r2, 4), *trip(p("project_" + m))]
                for m in MATCH
            ]
            + [[MODELS["batch"], "—", "—", *trip(p("batch"))]],
        ),
    ]
    out += [
        "## 3　第四轮点预测消融",
        table(
            [
                "方案",
                "典型值 RMSE",
                "典型值 MAE",
                "典型值 R²",
                "实测 RMSE",
                "实测 MAE",
                "实测 R²",
            ],
            [[MODELS[m], *trip(p(m)), *trip(p(m, target="event"))] for m in ABLATIONS],
        ),
        "固定本折获选树参数，每次只改变所列环节。无同 E 训练支持的工况在去树实验中仍使用树回退。树分支的特征消融不会移除局部回归所用的原始变量。",
    ]
    out += [
        "## 4　论文表 4 至表 5 的区间对照",
        "表中宽度为 80% 区间的平均宽度。覆盖率以接近相应标称水平为宜。WIS 综合四档区间和中位数，CRPS 评价完整分布。两种得分均越小越好。直接分位数独立用 TPE 搜索 32 组不同参数，附加校准在相同候选中按内层 WIS 选择尺度系数。",
        table(
            [
                "目标及方法",
                "80% 覆盖",
                "平均宽度",
                "85% 覆盖",
                "90% 覆盖",
                "95% 覆盖",
                "WIS",
                "CRPS",
            ],
            [
                [
                    FORMS[t] + " · " + NAMES[m],
                    pc(r.picp80),
                    f(r.mpiw80),
                    pc(r.picp85),
                    pc(r.picp90),
                    pc(r.picp95),
                    f(r.wis),
                    f(r.crps),
                ]
                for t in ("typical", "event")
                for m in DIST
                for r in [q(m, t)]
            ],
        ),
    ]
    out += [
        "## 5　论文表 6 的第四轮区间消融",
        table(
            [
                "批量版处理",
                "典型值覆盖",
                "平均宽度",
                "WIS",
                "实测覆盖",
                "平均宽度",
                "WIS",
            ],
            [[NAMES[m], *qtrip(q(m)), *qtrip(q(m, "event"))] for m in AUX],
        ),
        "表内标称覆盖率为 80%。固定已选参数，再分别关闭四项处理。典型值与单次实测的残差分布分别训练。第四轮完整区间已与原始输出逐个分位点复核。",
        "## 6　强对照与解释范围",
        table(
            ["方法", "典型值 RMSE", "MAE", "R²", "单次实测 RMSE", "MAE", "R²"],
            [
                [MODELS[m], *trip(p(m)), *trip(p(m, target="event"))]
                for m in [
                    "batch",
                    "joint_v2_material_raw",
                    "equal",
                    "stack",
                    "capmat",
                    "guarded",
                    "flex",
                ]
            ],
        ),
        "原均值材料回归在这三轮的典型值 RMSE 低于批量版。批量版整体没有单调保证。重复开发和评分使用相同的历史工况，不能把 294 条折外结果当作 294 个独立样本。",
        "[固定和五折点指标](results/scores/first_point_metrics.csv) · [区间指标](results/scores/first_interval_metrics.csv) · [逐折点预测](results/scores/first_point_cases.csv.gz) · [逐次区间评价](results/scores/first_interval_cases.csv.gz) · [方案](设计.md)",
    ]
    (HERE / "三次分组五折对比.md").write_text("\n\n".join(out) + "\n")


if __name__ == "__main__":
    build()
