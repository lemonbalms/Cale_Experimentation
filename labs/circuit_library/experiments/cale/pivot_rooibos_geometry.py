"""Describe the geometry at A38. Never use these summaries to select a path."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_rooibos as p
from experiments.cale.causal_stats import check

KEYS = ("d7", "p7", "u31", "u1", "u2", "u28", "u32", "u33", "u34")


def closure(x, y):
    # Only the complete carry and attention are complementary at this origin.
    return max(
        abs(np.array(x["d7"]) + y["d7"]).max(),
        abs(np.array(x["p7"]) - x["d7"] - y["d0"]).max(),
        abs(np.array(x["d0"]) - x["d7"] - y["p7"]).max(),
    )


def describe(raw, power, context):
    # Only first-to-last comparisons. Column 0 has B first and column 1 has B last in change.
    total = raw["d7"]
    out = {}
    for k in KEYS:
        v = raw[k]
        check(v.shape == total.shape and v.shape[-1] == 2, "placements")
        e = power[k]
        check(np.isclose(e[1], (v * v).sum()), "axis energy")
        pair = v[:, 0] - v[:, 1]
        out[k] = {
            "projected_fraction": float(e[1] / e[0]) if e[0] else None,
            "off_axis_after_rounding": float(e[4] / e[3]) if e[3] else None,
            "signed_alignment": float((v * total).sum() / (total**2).sum())
            if total.any()
            else None,
            "placement_order": {
                label: int(mask.sum())
                for label, mask in (
                    ("greater", pair > 0),
                    ("equal", pair == 0),
                    ("less", pair < 0),
                )
            },
            "placement_difference": float(pair.mean()),
            "comparisons": len(pair),
        }
    return {"context": context, "sources": out}


def main(root=p.ROOT):
    doc = json.loads((root / "pivot-rooibos.json").read_bytes())
    groups = {c: [[], []] for c in p.CONTEXTS}
    errors = []
    for j in range(3):
        name = f"pivot-621/trace-{j}.json"
        source = (root / name).read_bytes()
        check(hashlib.sha256(source).hexdigest() == doc["hashes"][name], "hash")
        rows = json.loads(source)["rows"]
        for i in range(0, 48, 2):
            errors.append(closure(rows[i]["alpha"], rows[i + 1]["alpha"]))
            block, c, _, _ = p.indices(i)
            groups[p.CONTEXTS[c]][block // 2].append((rows[i]["alpha"], rows[i]["geo"]))
    check(max(errors) < 1e-9 and len(errors) == 72, "complementary residuals")
    out = {}
    for context, (a, b) in groups.items():
        out[context] = {}
        for label, parts in (("1", a), ("2", b), ("all", a + b)):
            check(len(parts) == (24 if label == "all" else 12), "group coverage")
            raw = {k: np.array([x[k] for x, _ in parts]).reshape(-1, 2) for k in KEYS}
            power = {
                k: np.sum([g["energy"] for _, f in parts for g in f[k]], axis=0)
                for k in KEYS
            }
            out[context][label] = describe(raw, power, context)
    return {"max_closure_error": float(max(errors)), "contexts": out}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
