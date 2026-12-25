"""Recover saved models from disk and compare with original point and interval runs."""

import numpy as np

from poa_refine.base import tasks
from poa_refine.verify import read
from poa_typical.base import data, write
from poa_typical.distribution import QCOLS
from poa_typical.predict import COLUMNS

from .check import EX, run
from .predict import Model, read_inputs
from .train import FORMS, INTERVAL, METHOD, OUT, POINT


def reload_both():
    assert __debug__
    d = data()[1]
    results = []
    for stage in ("fixed", "full"):
        model = Model(stage)
        old = read(POINT / METHOD / stage / "pred.csv")
        q = {f: read(INTERVAL / METHOD / f / stage / "pred.csv.gz") for f in FORMS}
        for role, idx in zip(("train", "test"), tasks()[stage], strict=True):
            if not len(idx):
                continue
            x = (
                d.iloc[idx][COLUMNS]
                .copy()
                .assign(sample_id=d.iloc[idx].members)
                .reset_index(drop=True)
            )
            y = model.predict(x, details=True)
            if role == "test":
                ex = read_inputs(EX / "fixed_test.csv")
                np.testing.assert_array_equal(ex.sample_id, x.sample_id)
                np.testing.assert_array_equal(ex[COLUMNS], x[COLUMNS])
                y.to_csv(
                    EX / "fixed_expected.csv",
                    encoding="utf-8-sig",
                    index=False,
                    float_format="%.16g",
                )
            err = {
                "stage": stage,
                "role": role,
                "n": len(idx),
                "point_max_abs": float(
                    abs(
                        old.prediction.to_numpy()[idx] - y.x50_typical_m.to_numpy()
                    ).max()
                ),
            }
            for f in FORMS:
                actual = y[[f"{f}_{name}_m" for name in QCOLS]].to_numpy()
                err[f + "_max_abs"] = float(
                    abs(q[f][QCOLS].to_numpy()[idx] - actual).max()
                )
            assert max(a for k, a in err.items() if k.endswith("_max_abs")) < 1e-11
            results.append(err)
            print(err)
    run()
    write(OUT / "model_reload.json", results)


if __name__ == "__main__":
    reload_both()
