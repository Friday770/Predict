"""Optional frozen TabICLv2 comparison. No network access or fine-tuning."""

import hashlib
import os
import time

import numpy as np
import torch
from tabicl import TabICLRegressor

from common import DEV_REPS, RES, arrays, cv, features, load, report_cv, scores
from prepare import ROOT


class LocalICL(TabICLRegressor):
    def _load_model(self):
        # Only reuse fixed pretrained weights, never fold data or KV caches.
        if not hasattr(self, "model_"):
            super()._load_model()


def local_model(n=16):
    ckpt = ROOT / ".cache" / "tabicl.ckpt"
    assert (
        hashlib.sha256(ckpt.read_bytes()).hexdigest()
        == "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
    )
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.12, 0)
    print(
        "GPU",
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch.cuda.get_device_properties(0),
    )
    return LocalICL(
        n_estimators=n,
        model_path=ckpt,
        allow_auto_download=False,
        device="cuda",
        use_fa3=False,
        use_amp=False,
        batch_size=n,
        kv_cache=False,
        random_state=42,
        offload_mode=False,
    )


if __name__ == "__main__":
    m = local_model()
    x, y = arrays(load())
    ps = {}
    for view in [
        "raw",
        "phys",
        "plus",
        "geom",
        "rock",
        "log",
        "compact",
        "reduced",
        "lphys",
    ]:
        for log in [False, True]:
            start = time.time()
            f = features(x, view)
            yp = np.log(y) if log else y
            preds = {k: np.full((DEV_REPS, len(y)), np.nan) for k in ["mean", "median"]}
            for r, t, v in cv(len(y)):
                m.fit(f[t], yp[t])
                out = m.predict(f[v], output_type=["mean", "median"])
                for k, z in out.items():
                    preds[k][r, v] = np.exp(z) if log else np.maximum(z, 0)
            for k, a in preds.items():
                name = f"ICL-{view}-{log}-{k}"
                print(
                    name,
                    scores(y, a),
                    round(time.time() - start, 1),
                    torch.cuda.max_memory_allocated() // 2**20,
                    "MiB",
                )
                ps[name] = a
            report_cv(RES / "dev" / "tabicl", y, ps)
