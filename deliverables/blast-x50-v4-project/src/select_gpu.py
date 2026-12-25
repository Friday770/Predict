"""Pick GPU 5 if idle, then an idle GPU with headroom. Print an empty string for CPU."""

import os
import subprocess
import sys
import time

import numpy as np


def pick(data, block=()):
    samples = np.array(data)
    idx = samples[0, :, 0].astype(int)
    if not np.all(samples[:, :, 0] == idx):
        raise ValueError("GPU ordering changed between samples")
    free = samples[:, :, 1].min(0)
    avg = samples[:, :, 2].mean(0)
    candidates = [
        (int(card != 5), float(avg[j]), -float(free[j]), int(card))
        for j, card in enumerate(idx)
        if free[j] >= 6144 and avg[j] <= 15 and card not in block
    ]
    return min(candidates)[-1] if candidates else None


def choose(block=(), samples=5):
    given = os.environ.get("BLAST_GPU", "").strip()
    if given:
        if given == "cpu":
            return None
        if not given.isdigit():
            raise ValueError("BLAST_GPU should be a nonnegative integer or cpu")
        return int(given)
    data = []
    try:
        for i in range(samples):
            a = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
            data.append(np.loadtxt(a.splitlines(), delimiter=",", ndmin=2))
            if i < samples - 1:
                time.sleep(1)
        card = pick(data, block)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"GPU sampling unavailable ({exc}). Using CPU.", file=sys.stderr)
        return None
    use = np.array(data)
    print(
        f"GPU avg utilization {use[:, :, 2].mean(0).round(1)} | minimum free MiB {use[:, :, 1].min(0)} | selected {card if card is not None else 'CPU'}",
        file=sys.stderr,
    )
    return card


if __name__ == "__main__":
    gpu = choose([int(i) for i in sys.argv[1:]])
    print("" if gpu is None else gpu)
