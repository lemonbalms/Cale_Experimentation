"""How much does the local write recover beyond the lag-one value?"""

from math import comb

import numpy as np

from experiments.cale import pivot_lagflow_report as prev
from experiments.cale import pivot_writebridge_verify as v
from experiments.cale.causal_stats import check

p, base, stats = v.p, prev.base, prev.stats
WAYS = ("forward", "reverse")
EDITS = (
    ("m3", "m1"),
    ("m3", "m2"),
    ("m7", "m5"),
    ("m7", "m3"),
    ("m15", "m7"),
    ("m11", "m3"),
    ("m3", "k61"),
    ("m3", "v61"),
)
check(p.FAMILY == prev.p.FAMILY, "family")


def contribution(scores):
    z = [scores[f"m{i}"]["value"] for i in range(32)]
    avg = [
        sum(
            (z[n | bit] - z[n]) / (5 * comb(4, n.bit_count()))
            for n in range(32)
            if not n & bit
        )
        for bit in (1, 2, 4, 8, 16)
    ]
    check(
        abs(sum(avg) - 1) < 1e-10 and z[0] == 0 and z[31] == 1, "additive order average"
    )
    return avg


def sign(x):
    return prev.ref.sign(x)


def direction(a, b, routes, den, draws):
    red = {k: den - stats.count((z - b) ** 2) for k, z in routes.items()}
    scores = prev.values(red, den, draws)
    tests = {}
    for i in p.FOCUS:
        k, comp = f"m{i}", f"m{31 ^ i}"
        tests[k] = {
            "over": sign(2 * red[k] - den),
            "under": sign(den - 2 * red[comp]),
            "lead": sign(red[k] - red[comp]),
        }
        if f"rot{i}" in routes:
            tests[k]["rotation"] = sign(red[k] - red[f"rot{i}"])
    inc = {x + "-" + y: sign(red[x] - red[y]) for x, y in EDITS}
    # A score prediction using only singleton runs. The joint score is held out.
    single = sum((routes[f"m{k}"] - a for k in (1, 2, 4, 8, 16)), start=a)
    guesses = {
        "singles": single,
        "m1+m2": routes["m1"] + routes["m2"] - a,
        "m3+m4": routes["m3"] + routes["m4"] - a,
    }
    targets = {"singles": b, "m1+m2": routes["m3"], "m3+m4": routes["m7"]}
    err = {k: den - stats.count((z - targets[k]) ** 2) for k, z in guesses.items()}
    return {
        "scores": scores,
        "order": contribution(scores),
        "tests": tests,
        "increments": inc,
        "passed": sorted(
            k for k, x in tests.items() if all(t["pass"] for t in x.values())
        ),
        "additive": prev.values(err, den, draws),
    }


def metric(home, goal, fwd, rev, draws):
    den = stats.count((goal - home) ** 2)
    d = goal - home
    change = {k: den - stats.count((fwd[k] - rev[k] - d) ** 2) for k in p.MODES}
    tests = {f"m{i}": sign(2 * change[f"m{i}"] - den) for i in p.FOCUS}
    return {
        "forward": direction(home, goal, fwd, den, draws),
        "reverse": direction(goal, home, rev, den, draws),
        "sse": float(den.sum()),
        "swapped": prev.values(change, den, draws),
        "tests": tests,
    }


def tally(a):
    return [int(a.sum()), int(stats.count(a).astype(bool).sum())]


def winners(z):
    return np.where(z[..., 5] > z[..., 6], z[..., 3], -1)


def behavior(a, b, fwd, rev):
    left, right = map(winners, (a, b))
    move = (left >= 0) & (right >= 0) & (left != right)
    hit = {}
    extra = {}
    rows = {}
    for way, source, target, table in (
        ("forward", left, right, fwd),
        ("reverse", right, left, rev),
    ):
        hit[way] = {}
        extra[way] = {}
        rows[way] = {}
        for k, x in table.items():
            y = winners(x)
            h = move & (target == y)
            more = (source >= 0) & (y >= 0) & (source != y) & ~move
            hit[way][k] = h
            extra[way][k] = more
            rows[way][k] = {
                "matched": tally(h),
                "added": tally(more),
                "ties": tally(y < 0),
            }
    edits = {}
    for k, j in EDITS:
        edits[k + "-" + j] = {
            w: {
                "gained": tally(hit[w][k] & ~hit[w][j]),
                "lost": tally(hit[w][j] & ~hit[w][k]),
            }
            for w in WAYS
        }
    mutual = {
        k: {
            "matched": tally(hit["forward"][k] & hit["reverse"][k]),
            "added": tally(extra["forward"][k] | extra["reverse"][k]),
        }
        for k in p.MODES
    }
    return {"moves": tally(move), "rows": rows, "mutual": mutual, "edits": edits}, move


def block(y, draws):
    table = dict(zip(p.ARMS, y, strict=True))
    result = {}
    changed = []
    for bg, (lo, hi) in p.PAIRS.items():
        x, z = table[lo], table[hi]
        f, r = ({k: table[k + "." + side] for k in p.MODES} for side in (lo, hi))
        choices, move = behavior(x, z, f, r)
        changed.append(move)
        row = {
            "choices": choices,
            "eligibility": [base.eligibility([s]) for s in (x, z)],
            "metrics": {},
        }
        for key, j in (("near", 1), ("far", 2)):

            def gap(a, index=j):
                return a[..., 0] - a[..., index]

            row["metrics"][key] = metric(
                gap(x),
                gap(z),
                {k: gap(b) for k, b in f.items()},
                {k: gap(b) for k, b in r.items()},
                draws,
            )
        result[bg] = row
    return result, np.stack(changed, -1)


def run(root):
    y, audit = v.collect(root)
    draws = base.resample_counts(stats.old.draws(p))
    parts, moves = zip(*(block(z, draws) for z in y), strict=True)
    rows = [row for part in parts for row in part.values()]
    metrics = [m for row in rows for m in row["metrics"].values()]
    n = sum(
        len(m["tests"])
        + sum(
            sum(len(t) for t in m[way]["tests"].values()) + len(m[way]["increments"])
            for way in WAYS
        )
        for m in metrics
    )
    check(n == 568 and n < p.FAMILY, "test coverage")
    observed = tally(np.stack(moves, -1))
    eligible = all(e["eligible"] for row in rows for e in row["eligibility"])
    scores = {
        w: sorted(set.intersection(*(set(m[w]["passed"]) for m in metrics)))
        for w in WAYS
    }
    inc = {
        w: sorted(
            k
            for k in metrics[0][w]["increments"]
            if all(m[w]["increments"][k]["pass"] for m in metrics)
        )
        for w in WAYS
    }
    both = [
        k
        for k in scores["forward"]
        if k in scores["reverse"] and all(m["tests"][k]["pass"] for m in metrics)
    ]
    exact = sorted(
        k
        for k in p.MODES
        if observed[0]
        and all(
            row["choices"]["mutual"][k]["matched"] == row["choices"]["moves"]
            and not row["choices"]["mutual"][k]["added"][0]
            for row in rows
        )
    )
    check("m31" in exact or not observed[0], "closure")
    return {
        "spec": p.spec(),
        "parts": parts,
        "tests": n,
        "eligible": eligible,
        "scores": scores,
        "increments": inc,
        "confirmed": both if eligible else [],
        "exact": exact,
        "changes": observed,
        **audit,
    }


if __name__ == "__main__":
    result = run(p.ROOT)
    stats.write(p.ROOT / "pivot-writebridge.json", result)
    print(
        {
            k: result[k]
            for k in (
                "eligible",
                "tests",
                "scores",
                "increments",
                "confirmed",
                "exact",
                "changes",
                "normRange",
            )
        }
    )
