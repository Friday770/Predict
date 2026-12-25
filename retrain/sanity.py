"""End-to-end checks for the portable prediction files. No training stack is required."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from retrain.forecast import HOME, METHODS, Predictor, matrix, read_table
from retrain.refit import refit
from retrain.validate import score_cohort

ROOT = HOME.parent
DEMO = HOME / "examples"
TEMPLATE = ROOT / "examples" / "inputs.csv"
RECORDED = DEMO / "replay_events_21.csv"


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def check_model(stage, source, expected):
    fitted = Predictor(stage)
    for name in fitted.info["hashes"]:
        fitted._checked(name)
    ids, x = read_table(source)
    dest = rows(expected)
    assert ids == [z["sample_id"] for z in dest]
    if stage == "final":
        assert len(fitted.x) == 98 and set(fitted.options) == set(METHODS)
    else:
        assert len(fitted.x) + len(x) == 98 and not set(map(tuple, x)) & fitted.seen
    p = fitted.forecast(x, "all")
    # Confirm batch independence, chunk boundaries, float32 input and the single-model paths.
    extended = np.tile(x[::-1], (1 + 129 // len(x), 1))
    q = fitted.forecast(extended, "all")
    for name, y in p.items():
        np.testing.assert_allclose(
            y, [float(t[f"x50_{name}_m"]) for t in dest], atol=6e-11, rtol=0
        )
        np.testing.assert_allclose(
            np.tile(y[::-1], 1 + 129 // len(x)), q[name], atol=2e-10, rtol=0
        )
        np.testing.assert_allclose(
            fitted.predict(x[:1], name), y[:1], atol=2e-10, rtol=0
        )
    if stage == "final":
        np.testing.assert_allclose(
            fitted.predict(x.astype(np.float32)), p["point"], atol=1e-12, rtol=0
        )
        assert all("训练中已有相同输入" in note for *_, note in fitted.checks(fitted.x))
        for z in fitted.forecast(fitted.x, "all").values():
            assert np.isfinite(z).all() and (z >= 0).all()
        unseen = x[:1].copy()
        unseen[0, 6] = 99.0
        assert "未见弹性模量" in next(fitted.checks(unseen))[-1]
    print("PASS", stage, len(p), "models", len(x), "queries")


def reject(fn, *args):
    try:
        fn(*args)
    except (ValueError, FileExistsError):
        return
    raise AssertionError("Invalid input accepted")


def check_validation(folder):
    result = score_cohort(RECORDED, folder / "scores", "replay")
    info = json.loads((folder / "scores" / "audit.json").read_text())
    assert [info[k] for k in ["test_events", "test_groups", "new", "seen"]] == [
        21,
        20,
        20,
        0,
    ]
    for name, ref, r2 in [
        ("xgb_mix", "observed", 0.94087613315),
        ("consensus", "consensus", 0.9696289),
    ]:
        z = next(row for row in result if row["model"] == name and row["target"] == ref)
        assert z["n"] == 20 and abs(z["r2"] - r2) < 1e-6, z
    reject(score_cohort, RECORDED, folder / "scores", "replay")
    reject(score_cohort, RECORDED, folder / "training_records", "final")
    # One new event at an existing input and another one at an unseen input.
    first = rows(RECORDED)[0]
    f = folder / "two.csv"
    with f.open("w", newline="", encoding="utf8") as h:
        w = csv.DictWriter(h, fieldnames=list(first))
        w.writeheader()
        w.writerow(dict(first, sample_id="check1"))
        w.writerow(dict(first, sample_id="check2", e_gpa=59.8))
    new = score_cohort(f, folder / "separate")
    assert {r["scope"] for r in new} == {"new", "seen"}
    assert all(r["r2"] is None and r["n"] == 1 for r in new)
    print("PASS new / seen cohorts, 21-event replay, 20 conditions, declared R²")


def check_cli(folder):
    args = [sys.executable, "-m", "retrain.forecast"]
    p = folder / "output.csv"
    subprocess.run(
        [*args, str(TEMPLATE), "--model", "compare", "-o", str(p)], cwd=ROOT, check=True
    )
    actual = rows(p)
    assert len(actual) == len(rows(TEMPLATE))
    expected = rows(DEMO / "comparison.csv")
    for u, v in zip(actual, expected, strict=True):
        for k in u:
            if k.startswith("x50_"):
                assert abs(float(u[k]) - float(v[k])) < 2e-10
            else:
                assert u[k] == v[k]
    bad = folder / "bad.csv"
    bad.write_text("sample_id,s_b\nTest,1.2\n", encoding="utf8")
    reject(read_table, bad)
    for a in [np.nan, 0, -1, np.inf]:
        reject(matrix, [1, 2, 3, 4, 5, 6, a])
    reject(matrix, [])
    reject(matrix, [1] * 6)
    valid = p.read_bytes()
    r = subprocess.run(
        [*args, str(p), "-o", str(p)], cwd=ROOT, capture_output=True, check=False
    )
    assert r.returncode and p.read_bytes() == valid
    print("PASS CLI, output protection, invalid inputs")


def check_refit(folder):
    inputs = [("replay", DEMO / "replay_train_89.csv"), ("final", ROOT / "blast.csv")]
    for stage, path in inputs:
        if not path.exists() and stage == "final":
            continue
        out = folder / f"model-{stage}"
        meta = refit(path, out)
        reject(refit, path, out)
        assert len(rows(out / "conditions.csv")) == meta["n"]
        assert len(rows(out / "changes.csv")) == meta["events"]
        saved = Predictor(stage)
        fresh = Predictor(folder=out)
        x = Predictor().x
        np.testing.assert_array_equal(saved.x, fresh.x)
        np.testing.assert_allclose(
            saved.support["risk"], fresh.support["risk"], atol=1e-11, rtol=0
        )
        for key, pred in fresh.forecast(x, "all").items():
            np.testing.assert_allclose(pred, saved.predict(x, key), atol=2e-10, rtol=0)
        if stage == "replay":
            scores = score_cohort(RECORDED, folder / "independent-replay", folder=out)
            row = next(
                r
                for r in scores
                if r["model"] == "xgb_mix" and r["target"] == "observed"
            )
            assert row["n"] == 20 and abs(row["r2"] - 0.94087613315) < 1e-9
        print("PASS native XGBoost refit", stage, len(fresh.options), "fixed methods")


def run():
    if not __debug__:
        raise RuntimeError("请使用未设置 -O 的 Python 进行验证。")
    check_model("final", TEMPLATE, DEMO / "outputs.csv")
    check_model("replay", ROOT / "examples" / "heldout_inputs.csv", DEMO / "replay.csv")
    for key in "ABC":
        check_model(key, DEMO / f"batch_{key}.csv", DEMO / f"output_{key}.csv")
    with TemporaryDirectory(prefix="x50-") as tmp:
        check_validation(Path(tmp))
        check_cli(Path(tmp))
        check_refit(Path(tmp))


if __name__ == "__main__":
    run()
