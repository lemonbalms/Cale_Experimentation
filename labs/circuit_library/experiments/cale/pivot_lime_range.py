"""Post hoc scalar checks. Do term deletions stay between measured endpoints?"""

import hashlib
import json
from collections import defaultdict
from itertools import combinations

import numpy as np

from experiments.cale import pivot_lime as p
from experiments.cale import pivot_lime_data as data
from experiments.cale.causal_stats import check

CASES = {"AC": {"c2": "curve", "c0": "cross"}, "BD": {"c1": "cross", "c0": "cross"}}


def elements(x, term):
    # Origin, three single switches, endpoint. Compute pair effects and the
    # remaining three-way SiLU difference at the same additive up value.
    a, b, _ = np.moveaxis(x, -1, 0)
    da, db, ds = [z[:, 1:4] - z[:, :1] for z in (a, b, data.silu(a))]
    B = b[:, 0] + db.sum(1)
    pieces = {}
    for i, j in combinations(range(3), 2):
        name = "023"[i] + "023"[j]
        if term == "cross":
            v = ds[:, i] * db[:, j] + ds[:, j] * db[:, i]
        else:
            v = B * (
                data.silu(a[:, 0] + da[:, i] + da[:, j])
                - data.silu(a[:, 0])
                - ds[:, i]
                - ds[:, j]
            )
        pieces[name] = v
    if term == "curve":
        pieces["023"] = B * (
            data.silu(a[:, 0] + da.sum(1)) - data.silu(a[:, 0]) - ds.sum(1)
        ) - sum(pieces.values())
    return pieces


def locate(foreign, host, z):
    step = host - foreign
    direction = np.sign(step)
    y = (z - foreign) * direction
    d = abs(step)
    valid = d > 0
    bins = {
        "tie": ~valid,
        "behind": valid & (y < 0),
        "at_switch": valid & (y == 0),
        "between": valid & (y > 0) & (y < d),
        "at_host": valid & (y == d),
        "past_host": valid & (y > d),
    }
    check((sum(a.astype(int) for a in bins.values()) == 1).all(), "scalar bins")
    return {k: int(v.sum()) for k, v in bins.items()}


def analyze(rows, term, origin):
    grid = np.concatenate([v[0] for v in rows])
    branch = np.concatenate([v[1] for v in rows])
    part = data.terms(grid[:, :, None, :])[origin][term][:, 0]
    order = p.ORIGINS[origin]
    pieces = elements(grid[:, [p.MASKS.index(i) for i in order]], term)
    check(np.allclose(sum(pieces.values()), part, atol=1e-10, rtol=0), "pair closure")
    foreign, host = grid[:, -1, 2], grid[:, 0, 2]
    anchor = foreign if origin == "switch" else host
    z = data.bf16(anchor - part)
    loc = locate(foreign, host, z)
    # A direct check on observed logits is independent of emulated BF16 rounding.
    changed, original, exchanged = branch.T
    lead = (changed > original) & (changed > exchanged)
    return {
        "position": loc,
        "above_both": int(lead.sum()),
        "both": int((lead & ((z - host) * (host - foreign) > 0)).sum()),
        "mean": float(part.mean()),
        "components": {k: float(v.mean()) for k, v in pieces.items()},
        "share": {
            k: float((part @ v) / (part @ part)) if part @ part else None
            for k, v in pieces.items()
        },
    }


def main(root=p.ROOT):
    report = json.loads((root / "pivot-lime.json").read_bytes())
    check(report["spec"] == p.spec() and report["count"] == 152064, "measured plan")
    by_condition = defaultdict(list)
    pairs = p.pairs()
    for j in range(3):
        key = f"pivot-501/lime-{j}.json"
        buf = (root / key).read_bytes()
        check(hashlib.sha256(buf).hexdigest() == report["hashes"][key], "source")
        job = json.loads(buf)
        check(job["tokens"] == data.TOKENS[j] and job["job"] == j, "worker")
        for i in range(1, 32, 2):
            row = job["rows"][i]
            panel = p.PANELS[i // 8]
            words = [
                w for duo in pairs[i // 8 * 96 + j : (i // 8 + 1) * 96 : 3] for w in duo
            ]
            for c in panel[:2]:
                select = np.array([word[-1] == c for word in words])
                for g, t in CASES[panel[:2]].items():
                    idx = p.members(g)[0]
                    grid = np.asarray(row["vertices"])[select, :, idx]
                    scores = row["routes"][g]["scores"]
                    for origin in p.ORIGINS:
                        logits = np.stack(
                            [
                                np.asarray(scores[k])[select]
                                for k in (origin + "_" + t, "host", "switch")
                            ],
                            1,
                        )
                        by_condition[panel, c, g, t, origin].append(
                            (grid, logits[:, :, ord(c) - 65] - logits[:, :, 9])
                        )
    check(
        len(by_condition) == 32 and all(len(v) == 12 for v in by_condition.values()),
        "four wordings",
    )
    return {
        "post_hoc": True,
        "conditions": {
            ".".join(k): analyze(rows, *k[-2:]) for k, rows in by_condition.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
