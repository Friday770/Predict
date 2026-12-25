"""Export single-target X50 tables using only the final research package and Python 3.12."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

FIELDS = ["s_b", "h_b", "b_d", "t_b", "pf", "x_b", "e_gpa"]
HERE = Path(__file__).resolve().parent


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def output(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(rows, col, label, expected):
    y = [float(d[label]) for d in rows]
    e = [float(d[col]) - val for val, d in zip(y, rows, strict=True)]
    avg = math.fsum(y) / len(y)
    sse = math.fsum(x * x for x in e)
    r2 = 1 - sse / math.fsum((x - avg) ** 2 for x in y)
    values = [math.sqrt(sse / len(e)), math.fsum(map(abs, e)) / len(e), r2]
    for key, v in zip(("rmse", "mae", "r2"), values, strict=True):
        assert math.isclose(v, float(expected[key]), abs_tol=1e-12, rel_tol=0)
    return {"N": len(e), "rmse_m": values[0], "mae_m": values[1], "r2": r2}


def export(root, out):
    base = root / "poa_refine" / "results"
    src = root / "blast.csv"
    assert (
        digest(src)
        == "b8570daa0fe916cceb32fa1adba7e905bba511b5d048609e70e8de73a037c4fd"
    )
    raw = load(src)
    byid = {a["sample_id"]: a for a in raw}
    assert len(byid) == len(raw) == 110
    full = load(base / "limited/full_train_98.csv")
    x = {d["group"]: d for d in full}
    assert len(x) == len(full) == 98
    old = {d["group"]: d for d in load(base / "limited/fixed_train_78.csv")}
    latest = load(base / "lightmat/fixed.csv")
    for d in latest:
        d.update({k: x[d["group"]][k] for k in FIELDS})
    for d in full:
        d["light"] = d["u"]
    train = [d for d in latest if d["role"] == "train"]
    test = [d for d in latest if d["role"] == "test"]
    assert len(train) == 78 and len(test) == 20
    assert {d["group"] for d in train} == set(old)
    assert {d["group"] for d in test} == set(x) - set(old)
    assert {d["group"] for d in latest} == set(x)
    assert sum(int(d["n"]) for d in test) == 21
    for d in train:
        assert abs(float(d["light"]) - float(old[d["group"]]["u"])) < 1e-12
    info = {"sha256_blast": digest(src)}
    positions = []
    for key, rows in [("train_78", train), ("test_20", test), ("full_98", full)]:
        rows.sort(key=lambda d: int(d["group"]))
        assert len(rows) == len(
            {tuple(map(float, [d[k] for k in FIELDS])) for d in rows}
        )
        for pos, d in enumerate(rows, 1):
            members = d["members"].split("|")
            n = int(d["n"])
            assert n == len(members)
            y = math.fsum(float(byid[k]["x50_m"]) for k in members) / n
            assert abs(y - float(d["y"])) < 1e-12
            assert all(
                float(d[c]) == float(byid[k][c]) for c in FIELDS for k in members
            )
            limit = 0.03 / math.sqrt(n)
            light = min(
                y + limit, max(y - limit, y * 0.30 + float(d["typical"]) * 0.70)
            )
            assert abs(float(d["light"]) - light) < 1e-12
            positions.append(
                {
                    "dataset": key,
                    "data_row": pos,
                    "group": d["group"],
                    "members": d["members"],
                    "n": n,
                    "mean_m": y,
                    "typical_m": d["typical"],
                    "light_m": d["light"],
                    "light_shift_m": light - y,
                    "bound_m": limit,
                }
            )
        for goal in ("light", "typical"):
            header = "x50_" + goal + "_m"
            dest = out / goal / (key + ".csv")
            values = [{**r, header: r[goal]} for r in rows]
            output(dest, values, FIELDS + [header])
            tab = load(dest)
            assert list(tab[0]) == [*FIELDS, header] and len(tab) == len(rows)
            assert all(
                all(r[k] == a[k] for k in r) for r, a in zip(tab, values, strict=True)
            )
    output(out / "row_map.csv", positions, list(positions[0]))
    scores = load(base / "lightmat/metrics.csv")
    pred_rows = []
    for role, rows in [("train", train), ("test", test)]:
        for model, goal in [
            ("batch", "typical"),
            ("lightmat", "light"),
            ("capmat", "typical"),
            ("guarded", "typical"),
        ]:
            (ref,) = [
                d
                for d in scores
                if d["role"] == role
                and d["scope"] == "fixed"
                and d["target"] == goal
                and d["method"] == model
            ]
            info[role + "_" + model] = verify(rows, model, goal, ref)
        for i, r in enumerate(rows, 1):
            pred_rows.append(
                {
                    "role": role,
                    "data_row": i,
                    "members": r["members"],
                    "mean_m": r["y"],
                    "typical_m": r["typical"],
                    "batch_pred_m": r["batch"],
                    "guarded_pred_m": r["guarded"],
                    "capmat_pred_m": r["capmat"],
                    "light_m": r["light"],
                    "lightmat_pred_m": r["lightmat"],
                }
            )
    output(out / "fixed_predictions.csv", pred_rows, list(pred_rows[0]))
    (out / "verified.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for key in ["README.md", "export.py"]:
        if (out / key).resolve() != (HERE / key).resolve():
            shutil.copyfile(HERE / key, out / key)
    names = [
        "README.md",
        "export.py",
        "verified.json",
        "row_map.csv",
        "fixed_predictions.csv",
    ] + [
        f"{d}/{s}.csv"
        for d in ["light", "typical"]
        for s in ["train_78", "test_20", "full_98"]
    ]
    manifest = "".join(digest(out / n) + "  " + n + "\n" for n in names)
    (out / "MANIFEST.sha256").write_text(manifest, encoding="utf-8")
    name = out.parent / "blast-x50-v4-data.zip"
    with ZipFile(name, "w", compression=ZIP_DEFLATED) as z:
        for k in [*names, "MANIFEST.sha256"]:
            z.write(out / k, k)
    with ZipFile(name) as z:
        assert z.testzip() is None and len(z.namelist()) == 12
        for k in names:
            assert z.read(k) == (out / k).read_bytes()
    print(info["test_batch"], info["test_lightmat"], name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("project", type=Path)
    p.add_argument("new_directory", type=Path)
    args = p.parse_args()
    dest = args.new_directory.resolve()
    if dest.exists() and dest != HERE:
        p.error("请使用一个新目录。")
    if (dest.parent / "blast-x50-v4-data.zip").exists():
        p.error("目标目录的上一级已存在 blast-x50-v4-data.zip。")
    dest.mkdir(parents=True, exist_ok=True)
    export(args.project.resolve(), dest)
