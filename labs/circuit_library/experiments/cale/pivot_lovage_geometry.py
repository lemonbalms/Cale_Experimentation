"""Post hoc geometric check of the unselected endpoint under B-axis projection."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.cale import pivot_lovage as p
from experiments.cale import pivot_lovage_report as report
from experiments.cale.causal_stats import check


def slopes(rows):
    # Centering would alter the logit displacement of each individual token.
    a = np.asarray(rows, dtype=np.float64)
    check(
        a.ndim == 2 and len(a) == 26 and np.isfinite(a).all() and a[1] @ a[1] > 0,
        "rows",
    )
    return a @ a[1] / (a[1] @ a[1])


def moments(pairs):
    beta, x, y = np.asarray(pairs, dtype=np.float64).T
    predicted = beta * x
    return {
        "n": len(x),
        "B_direct": float(x.mean()),
        "predicted_other": float(predicted.mean()),
        "actual_other": float(y.mean()),
        "mean_abs_error": float(abs(predicted - y).mean()),
        "zero_error": float(abs(y).mean()),
    }


def compare(beta, root=p.ROOT):
    d = json.loads((root / "pivot-lovage.json").read_bytes())
    sums = defaultdict(list)
    for j in range(3):
        name = f"pivot-609/trace-{j}.json"
        payload = (root / name).read_bytes()
        check(
            hashlib.sha256(payload).hexdigest() == d["hashes"][name], "worker identity"
        )
        for i, row in enumerate(json.loads(payload)["rows"]):
            if i // 4 % 3:
                continue
            bank = row["arms"]["axis"]["scores"]
            seq = [w for pair in p.words(i)[j::3] for w in pair]
            for mode in ("p", "d"):
                source = bank.get(mode + "0", row["baseline"])
                for w, a, b, only, drop in zip(
                    seq,
                    source,
                    bank[mode + "7"],
                    bank[mode + "+axis"],
                    bank[mode + "-axis"],
                    strict=True,
                ):
                    # The X score sits in column 1 for B targets, column 0 for X.
                    idx = int(w[p.position(i)] == "B")
                    x = w[5 * (1 - i % 2)] if idx else w[p.position(i)]
                    check(
                        x != "B" and a[1 - idx] == a[3] and b[1 - idx] == b[3],
                        "alignment",
                    )
                    for op, actual in (
                        ("only", only[idx] - a[idx]),
                        ("need", b[idx] - drop[idx]),
                    ):
                        key = f"{mode}.{op}.{'B' if idx else 'X'}"
                        sums[key].append((beta[ord(x) - 65], b[3] - a[3], actual))
    check(len(sums) == 8 and all(len(a) == 768 for a in sums.values()), "coverage")
    return {
        "min": float(min(beta[4:])),
        "max": float(max(beta[4:])),
        "by_group": {k: moments(v) for k, v in sums.items()},
    }


def read(model):
    from safetensors import safe_open

    from experiments.cale import pivot_lovage_gpu as gpu

    index = model / "model.safetensors.index.json"
    check(gpu.pre.sha(index) == p.spec()["index"], "index")
    key = "lm_head.weight"
    weights = gpu.preflight.check_index(gpu.preflight.read(index))
    with safe_open(model / weights[key], framework="pt", device="cpu") as f:
        w = f.get_slice(key)[32:58]
        check(gpu.port.ferry.edit.digest(w[1]) == report.B_ROW, "vocabulary")
        return slopes(w.double().numpy())


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            compare(read(Path(sys.argv[1]))), allow_nan=False, sort_keys=True, indent=2
        )
    )
