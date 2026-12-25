"""Development sensitivity of PSO to its search dimension and shrinkage."""

import time

from common import RES, arrays, criterion, report_cv, write_json
from research import collect, output, scenarios
from swarm import train_swarm
from weighted import predict, training

AXES = {
    "repeat": (7,),
    "trend": (8, 9),
    "smoothing": (1, 7, 8, 9),
    "kernel": (0, 1, 5, 6),
    "geometry": (2, 3, 4),
    "tail": (6, 7, 9),
    "support": (1, 2, 3, 4, 7, 9),
    "stability": (1, 7, 9),
    "huber": (7, 9),
}


def main():
    import torch

    from mlp import init_gpu

    init_gpu()
    torch.set_float32_matmul_precision("highest")
    for key, d, z in scenarios("pilot"):
        dest = output("pilot", key, "dimensions")
        dest.mkdir(exist_ok=True, parents=True)
        if (dest / "test.json").exists():
            continue
        st = time.monotonic()
        x, y = arrays(d)
        v = arrays(z)[0]
        n = d.n.to_numpy()
        out = {}
        chosen = {}
        for label, axes in AXES.items():
            for pen in [0.0, 0.003, 0.02]:
                q, p, _trace = train_swarm(
                    d, steps=24, penalty=pen, reps=5, axes=axes, seed=16453
                )
                k = label + "_" + str(pen)
                out[k] = predict(training(x, y, n, q), v)
                chosen[k] = {"params": q.mean(0), "inner": criterion(y, p.mean(0))}
        write_json(dest / "selected.json", chosen)
        write_json(dest / "test.json", {"group": z.group.to_numpy(), "pred": out})
        print(
            key,
            round(time.monotonic() - st, 2),
            torch.cuda.max_memory_allocated() // 2**20,
            "MiB",
        )
    d, ps = collect("pilot", ["dimensions"])
    print(
        report_cv(RES / "pilot" / "dimensions", arrays(d)[1], ps).to_string(index=False)
    )


if __name__ == "__main__":
    main()
