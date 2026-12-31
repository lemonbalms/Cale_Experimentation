"""Pair exact recoveries and bootstrap whole stems, keeping panel sizes fixed."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_hyssop as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_lovage_cases import compare, strict

RECOVER = {"14": "dm6", "23": "dm9", "1": "dm14", "4": "dm7", "A": "d0"}
TRACK = (
    "total",
    "pA",
    "dA",
    "pOnly14",
    "dOnly14",
    "pNeed14",
    "dNeed14",
    "putcarry",
    "dropcarry",
    "putattention",
    "dropattention",
    "putcontent",
    "dropcontent",
    "putgain",
    "dropgain",
)


def path(x, y):
    return x[0] - x[1] - y[0] + y[1]


def interval(nums, denom):
    keep = denom > 0
    n = int(keep.sum())
    if n == 0:
        return {"draws": 0, "ci": None}
    return {
        "draws": n,
        "ci": np.quantile(nums[keep] / denom[keep], [0.025, 0.975]).tolist(),
    }


def score(rows, draws):
    report = compare(rows)
    summary = report["totals"]
    loss = summary["losses"]
    counts = report["transitions"]
    gains = {k: counts[code]["regained"] for k, code in RECOVER.items()}
    ok = (
        loss >= 10
        and gains["14"] > gains["23"]
        and gains["14"] * 2 >= loss
        and counts[RECOVER["14"]]["new_loss"] == 0
    )
    data = np.zeros((draws.shape[1], 4 + len(RECOVER) + len(TRACK)))
    overlap = 0
    for stem, x, _, results in rows:
        lost = strict(x) and not strict(results["d7"])
        wins = [lost and strict(results[key]) for key in RECOVER.values()]
        overlap += int(wins[0] and wins[1])
        states = {"p0": x, **results}
        gaps = [path(*(states[k] for k in p.PAIRS[name])) for name in TRACK]
        data[stem] += [1, lost, wins[0] - wins[1], strict(x), *wins, *gaps]
    check((data[:, 0] == 8).all() and data[:, 1].sum() == loss, "stem rows")
    m = draws @ data
    ci = {k: interval(m[:, 4 + j], m[:, 1]) for j, k in enumerate(RECOVER)}
    ci["difference"] = interval(m[:, 2], m[:, 1])
    gaps = {
        k: {
            "mean": float(c.mean() / 8),
            **interval(m[:, j + 4 + len(RECOVER)], m[:, 0]),
        }
        for j, (k, c) in enumerate(
            zip(TRACK, data[:, 4 + len(RECOVER) :].T, strict=True)
        )
    }
    return {
        **report,
        "overlap": overlap,
        "gains": gains,
        "pass": ok,
        "rates": ci,
        "gap": gaps,
    }


def main(root=p.ROOT):
    d = json.loads((root / "pivot-hyssop.json").read_bytes())
    groups = {k: [[], []] for k in p.CONTEXTS}
    for j in range(3):
        name = f"pivot-613/trace-{j}.json"
        buf = (root / name).read_bytes()
        check(hashlib.sha256(buf).hexdigest() == d["hashes"][name], "worker hash")
        for i, r in enumerate(json.loads(buf)["rows"]):
            panel, c, _, _ = p.indices(i)
            for n, (base, count) in enumerate(
                zip(r["baseline"], r["second_count"], strict=True)
            ):
                arm = {k: v[n] for k, v in r["arms"]["axis"]["scores"].items()}
                groups[p.CONTEXTS[c]][panel].append(
                    (3 * (n // 2) + j, base, count, arm)
                )
    rng = np.random.default_rng(p.SEED)
    w = [rng.multinomial(96, [1 / 96] * 96, size=10000) for _ in range(2)]
    out = {}
    for context, panels in groups.items():
        paired = {str(i + 1): score(rows, w[i]) for i, rows in enumerate(panels)}
        both = panels[0] + [(n + 96, *row) for n, *row in panels[1]]
        paired["all"] = score(both, np.concatenate(w, axis=1))
        paired["replicated"] = paired["1"]["pass"] and paired["2"]["pass"]
        frames = [
            row
            for k, pair in d["frames"].items()
            if k.split(".")[1] == context
            for row in pair.values()
        ]
        for k, g in paired["all"]["gap"].items():
            check(
                abs(g["mean"] - sum(r["means"][k][0] for r in frames) / 16) < 1e-10,
                "gap mean",
            )
        for k, t in paired["all"]["transitions"].items():
            check(
                sum(sum(r["matrix"][k][b][0] for b in range(3)) for r in frames)
                == t["wins"],
                "paired wins",
            )
        out[context] = paired
    return out


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, sort_keys=True, indent=2))
