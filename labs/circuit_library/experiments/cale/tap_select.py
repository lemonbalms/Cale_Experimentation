"""Select sparse lag-one V weights from the frozen geometry before measuring new inputs."""

import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.cale import contrast_plan as prior
from experiments.cale import contrast_space as s
from experiments.cale import preflight
from experiments.cale.causal_stats import check

SIZES = (32, 128)
ARMS = ("target", "control0", "control1")
KEY = "model.language_model.layers.38.linear_attn.conv1d.weight"
BASIS = "eb81e5bd5e172d147e28a1c4b945227273b600d7f445d5c3f01030502a444bcb"


def select(w, basis):
    check(
        w.ndim == 1 and basis.shape == (3, len(w)) and np.isfinite(w).all(),
        "filter shape",
    )
    # Budget two disjoint equal-magnitude controls for every selected coefficient.
    budget = Counter(abs(w))
    leverage = np.sum(basis**2, axis=0)
    top = []
    for i in np.argsort(-leverage, kind="stable"):
        value = abs(w[i])
        if value and budget[value] >= 3:
            budget[value] -= 3
            top.append(int(i))
            if len(top) == max(SIZES):
                break
    check(len(top) == max(SIZES), "no exact magnitude matches")
    rng = np.random.default_rng(291961)
    pool = {}
    for i in rng.permutation(len(w)):
        if i not in top:
            pool.setdefault(abs(w[i]), []).append(int(i))
    groups = [top] + [[pool[abs(w[i])].pop() for i in top] for _ in range(2)]
    check(len({i for group in groups for i in group}) == 3 * max(SIZES), "collision")
    rows = {}
    for name, indices in zip(ARMS, groups, strict=True):
        check(np.array_equal(abs(w[top]), abs(w[indices])), "inexact control")
        rows[name] = {
            "index": indices,
            "values": w[indices].tolist(),
            "leverage": leverage[indices].tolist(),
        }
    return rows


def mapping(root, w):
    train = root / prior.SEEDS[prior.TRAIN]
    check(s.sha(train / "basis.npz") == BASIS, "unknown discovery basis")
    learned = s.load_basis(train)["v"]
    check(w.shape == (8192, 1, 4), "unexpected convolution")
    v = w[4096:, 0, 2]
    return {
        "revision": preflight.REVISION,
        "key": KEY,
        "basis": BASIS,
        "offset": 4096,
        "lag_index": 2,
        "widths": list(SIZES),
        "kernel": w.shape[-1],
        "coefficient_sha": hashlib.sha256(w.astype("<f4").tobytes()).hexdigest(),
        "full_norm": float(np.linalg.norm(v.astype(float))),
        "groups": select(v, learned),
    }


def main(source, root):
    from safetensors import safe_open

    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    with safe_open(source / ix[KEY], framework="pt") as f:
        w = f.get_tensor(KEY).float().numpy()
    record = mapping(root, w)
    path = root / "tap-weight-map.json"
    from experiments.cale import contrast_forecast as forecast

    forecast.write(path, record)
    print(
        s.sha(path),
        {
            k: [sum(g["leverage"][:n]) / 3 for n in SIZES]
            for k, g in record["groups"].items()
        },
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
