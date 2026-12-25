"""Offline X50 forecasts with the selected POA-diverse batch model."""

from argparse import ArgumentParser
from pathlib import Path

from poa_refine.predict import Model as BatchModel
from poa_refine.predict import read_inputs

ROOT = Path(__file__).resolve().parent


class Model(BatchModel):
    """Use only the two selected exports. No training or access to prior runs."""

    def __init__(self, stage="full", intervals=True):
        super().__init__(
            stage=stage, method="batch", root=ROOT / "models", intervals=intervals
        )

    def predict(self, frame, threshold=0.2, details=False):
        out = super().predict(frame, threshold=threshold, details=details)
        out.insert(2, "optimizer", "POA-diverse")
        return out


def main():
    p = ArgumentParser(
        description="改进 POA 批量模型，预测 X50 典型值与两类区间，单位 m。"
    )
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--stage",
        choices=("fixed", "full"),
        default="full",
        help="新工况用 full，历史回放用 fixed",
    )
    p.add_argument("--threshold", type=float, default=0.2, help="超限阈值，单位 m")
    p.add_argument("--details", action="store_true", help="输出每类 19 个分位点")
    p.add_argument("--point-only", action="store_true", help="仅输出确定值及输入检查")
    a = p.parse_args()
    if (
        a.output.suffix.lower() != ".csv"
        or a.output.exists()
        or a.output.is_symlink()
        or a.output.resolve() == a.input.resolve()
    ):
        p.error("请指定新的 CSV 路径，已有文件不会被覆盖。")
    try:
        inp = read_inputs(a.input)
        out = Model(a.stage, intervals=not a.point_only).predict(
            inp, a.threshold, a.details
        )
        a.output.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(
            a.output, encoding="utf-8-sig", index=False, mode="x", float_format="%.16g"
        )
    except (ValueError, OSError, ArithmeticError) as err:
        p.error(str(err))
    print(f"POA-diverse / {a.stage} 已保存 {len(out)} 条预测至 {a.output}，单位 m。")
    print("同一批次内相同 E 的不同工况可相互影响。未提供 batch_id 时整份文件视作一批。")
    if out.match.ne("new").any():
        print("部分工况或等效输入曾用于拟合，请查看 match。")
    if out.check.ne("within_marginal_ranges").any():
        print("部分输入超出训练范围或同 E 工况不足，请查看 check。")


if __name__ == "__main__":
    main()
