"""Self-test for both exported stages. Uses only the inference dependencies."""

import numpy as np
import pandas as pd

from poa_typical.distribution import QCOLS

from .predict import ROOT, Model, read_inputs

EX = ROOT / "examples"
NUMERIC = [
    "x50_typical_m",
    *[f"{form}_{name}_m" for form in ("typical", "event") for name in QCOLS],
]


def same(a, b):
    np.testing.assert_allclose(
        a[NUMERIC].to_numpy(), b[NUMERIC].to_numpy(), atol=1e-11, rtol=0
    )


def run():
    if not __debug__:
        raise ValueError("请正常运行，无需 -O 选项。")
    x = read_inputs(EX / "fixed_test.csv")
    for stage in ("fixed", "full"):
        m = Model(stage)
        p = m.predict(x, details=True)
        assert (p.optimizer == "POA-diverse").all()
        assert (p.match == ("new" if stage == "fixed" else "seen_original")).all()
        if stage == "fixed":
            expected = read_inputs(EX / "fixed_expected.csv")
            pd.testing.assert_frame_equal(
                p.assign(batch_id=p.batch_id.astype(str)),
                expected,
                rtol=0,
                atol=1e-11,
                check_dtype=False,
            )
        same(p, m.predict(x.iloc[::-1], details=True).iloc[::-1])
        same(p, m.predict(x.assign(x50_m=999.0), details=True))
        dup = m.predict(pd.concat([x, x], ignore_index=True), details=True)
        same(p, dup.iloc[: len(x)])
        same(p, dup.iloc[len(x) :])
        split = x.assign(batch_id=np.where(np.arange(len(x)) % 2, "two", "one"))
        z = m.predict(split, details=True)
        for n, df in split.groupby("batch_id"):
            same(z[z.batch_id == n], m.predict(df, details=True))
        np.testing.assert_allclose(
            Model(stage, intervals=False).predict(x).x50_typical_m,
            p.x50_typical_m,
            atol=1e-11,
            rtol=0,
        )
        assert m.predict(x.iloc[:1].assign(e_gpa=9999)).check.item() == "unseen_E"
        for bad in (
            x.iloc[:0],
            x.assign(pf=0),
            x.assign(x_b=np.nan),
            x.assign(batch_id=""),
            x.drop(columns="t_b"),
        ):
            try:
                m.predict(bad)
            except ValueError:
                continue
            raise AssertionError("无效输入未拒绝")
        print(stage, "通过，已检查点预测、38 个分位点、批次隔离、行顺序和异常输入。")


if __name__ == "__main__":
    run()
