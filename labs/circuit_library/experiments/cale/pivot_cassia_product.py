"""Descriptive four-cell decomposition using measured operands and output logits."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_cassia as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_caraway_report import bf


def components(g, u, v, w):
    # The four native operands are BF16. Expand the real-valued product first.
    delta = v * w - g * u
    du = g * (w - u)
    dg = (v - g) * u
    cross = (v - g) * (w - u)
    check(np.array_equal(delta, du + dg + cross), "product identity")
    return {
        "gate": g,
        "up": u,
        "original": g * u,
        "up_only": du,
        "gate_only": dg,
        "interaction": cross,
        "joint": delta,
        "rounded_joint": bf(v * w) - bf(g * u),
    }


def measure(ref, src, idx):
    def read(q, k):
        x = np.asarray(q[k], dtype=float)[idx]
        check(np.isfinite(x).all() and np.array_equal(x, bf(x)), "BF16 operands")
        return x

    g, u = read(ref, "gate"), read(ref, "up")
    v, w = read(src, "gate"), read(src, "up")
    result = components(g, u, v, w)
    orig = np.asarray(ref["baseline"])[idx, 1]
    for k in ("up", "gate", "both"):
        result["B_" + k] = np.asarray(ref["arms"][k][0])[idx, 1] - orig
    result["B_interaction"] = result["B_both"] - result["B_up"] - result["B_gate"]
    return result


def report(root=p.ROOT):
    d = json.loads((root / "pivot-cassia.json").read_bytes())
    jobs = []
    for j in range(3):
        k = f"pivot-593/cassia-{j}.json"
        b = (root / k).read_bytes()
        check(hashlib.sha256(b).hexdigest() == d["hashes"][k], "replay scores")
        jobs.append(json.loads(b)["rows"])
    result = {}
    for c, context in enumerate(p.CONTEXTS):
        for target in (True, False):
            rows = []
            for i in range(24):
                if i // 4 % 3 != c:
                    continue
                z = i % 2 if target else 1 - i % 2
                cells = [measure(job[i], job[i ^ 1], slice(z, None, 2)) for job in jobs]
                row = {
                    k: float(np.concatenate([a[k] for a in cells]).mean())
                    for k in cells[0]
                }
                t = d["trials"][
                    f"{i // 12 + 1}.{context}.{p.LABELS[i // 2 % 2]}.{i % 2}"
                ]
                for k in ("up", "gate", "both"):
                    index = t["labels"].index(f"{z}_{k}_rotate.B")
                    check(
                        row["B_" + k] == (1 if target else -1) * t["mean"][index][0],
                        "signed output",
                    )
                rows.append(row)
            check(len(rows) == 8, "matched slices")
            result[context + (".B" if target else ".other")] = {
                k: float(np.mean([row[k] for row in rows])) for k in rows[0]
            }
    return result


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True))
