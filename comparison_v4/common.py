"""Read frozen V3 / V4 splits and checkpoints, keep new outputs separate."""

from pathlib import Path

from poa_refine.base import OUT as V4
from poa_refine.base import tasks
from poa_typical.base import OUT as V3

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OLD = tuple(f"cv_{r:02d}_{k}" for r in range(20) for k in range(5))
FRESH = tuple(f"fresh_{r:02d}_{k}" for r in range(20) for k in range(5))
PRIOR = ("fixed",) + OLD[:15]
ALL = ("fixed",) + OLD + FRESH
NEW = OLD[15:] + FRESH
COMPARE = ("rf", "bp", "svr", "cat", "lgb")
ABLATE = ("seven", "nobd", "free")
DIRECT = ("direct", "direct_events")


def point_path(key, name):
    if name == "poa":
        return (V4 / "reference" if key in FRESH else V3 / "point") / name / key
    if name in COMPARE + ABLATE:
        return (V3 if key in PRIOR else OUT) / "point" / name / key
    return V4 / "point" / name / key


def interval_path(key, name):
    if name in DIRECT:
        return (V3 if key in PRIOR else OUT) / "interval" / name / key
    return V4 / "interval" / "batch" / name / key


def selected(subset):
    return {
        "all": ALL,
        "prior": PRIOR,
        "new": NEW,
        "old": OLD,
        "fresh": FRESH,
        "fixed": ("fixed",),
        "cv3": OLD[:15],
    }[subset]


def check_input():
    from poa_typical.base import data

    data()
    assert len(set(ALL)) == 201 and len(set(NEW)) == 185
    assert all(k in tasks() for k in ALL)
