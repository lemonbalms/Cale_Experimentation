"""Factor the frozen bypass readout and test controlled transfer at each corner."""

import json

from experiments.cale import pivot_iris as p
from experiments.cale import pivot_ribbon_report as prior
from experiments.cale import pivot_spine_report as spine
from experiments.cale.causal_stats import check

s = prior.s
N = p.NATIVE


def validate(row, i):
    check(set(row) == {"scores", "turns"}, "419 keys")
    s.coverage(row, p)


def evaluate(pair, j, base):
    first, last = pair
    old = first[N]["C"][:, j]
    source = base["verdict"]["core"]["forward"]

    def sign(x, y):
        return s.sign(x, y, p.FAMILY)

    def v(mask, x="T", src="core", cue=last):
        return cue[p.arm(src, mask)][x][:, j]

    tests = {}
    controlled = {}
    for mask in range(1, 8):
        t = v(mask)
        stats = {
            "overNative": sign(t, v(0)),
            "overFirst": sign(t, v(mask, cue=first)),
            "loss": sign(v(0, "C"), v(mask, "C")),
        }
        for kind in ("plus", "minus"):
            stats[kind] = sign(t, v(mask, src="core." + kind))
        tests[str(mask)] = stats
        kept = int((v(mask, "C", cue=first) & old).sum()) >= 0.95 * old.sum()
        controlled[str(mask)] = bool(
            source and kept and all(x["pass"] for x in stats.values())
        )
    contribution = {}
    for bit in p.BITS:
        omit = 7 ^ bit
        rec = {
            "drop": sign(v(7), v(omit)),
            "reverse": sign(v(omit), v(7)),
            "recover": sign(v(omit, "C"), v(7, "C")),
            "hurt": sign(v(7, "C"), v(omit, "C")),
        }
        tests["omit" + str(bit)] = rec
        contribution[str(bit)] = (
            controlled["7"]
            and controlled[str(bit)]
            and rec["drop"]["pass"]
            and rec["recover"]["pass"]
        )
    gap = s.r.at(pair, "loss", j)
    allocation = {
        "T": spine.contributions([float(v(i).mean()) for i in range(8)]),
        "loss": spine.contributions(
            [float(gap[p.arm("core", i)].mean()) for i in range(8)]
        ),
    }
    return {
        "source": source,
        "controlled": controlled,
        "contribution": contribution,
        "tests": tests,
        "allocation": allocation,
    }


def collect(jobs, plan, prior_report, fn):
    rows = [s.collect(jobs, i, plan) for i in range(24)]
    frames = {}
    cells = {}
    for i, (desc, _) in enumerate(rows):
        panel = plan.PANELS[i // 8]
        verb, word, cue = plan.FRAMES[i % 8]
        key = f"{panel}.{verb}.{word}"
        frames[key + "." + cue] = desc
        if i % 2:
            pair = [v for d, v in rows[i - 1 : i + 1]]
            for j, ch in enumerate(panel):
                tag = key + "." + ch
                cells[tag] = fn(pair, j, prior_report["cells"][tag], panel, tag)
    return {"spec": plan.spec(), "frames": frames, "cells": cells}


def main(root=p.ROOT):
    jobs, meta = prior.load(root, p, "iris", 419, validate)
    shared = prior.shared(root, meta, jobs, p.prev, "ribbon", 418, [N])
    out = collect(jobs, p, shared, lambda pair, j, base, *args: evaluate(pair, j, base))
    count = sum(len(t) for c in out["cells"].values() for t in c["tests"].values())
    check(count == 1128 <= p.FAMILY, "419 tests")
    return {**out, **meta, "count": count}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
