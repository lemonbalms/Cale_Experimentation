"""Same-example conjunctions, distinct from the primary score and winner tests."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import span_data as d
from experiments.cale import span_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN

CUBE = ("base", "l", "j", "r", "lj", "lr", "jr", "ljr")
NEED = ("l", "j", "r", "lj", "lr", "jr", "ljr")
PROTOCOL = {
    "timing": "Descriptive protocol after native qualification, before seeing intervention scores. Cannot replace the registered gates.",
    "sample": "For each displayed slot 1 and 2 and initial letter order AB/BA separately, 4 matched rows x 96 lists. Count ties and third choices explicitly as exceptions. No filtering on success.",
    "patterns": "With digits untouched, classify exact truth tables over L,J,R. A row must have the original winner on each subset not containing every required part, and the peer on every subset containing them. No majority mapping. Compare live and fixed on the same rows.",
    "paths": "For each of J and R use cumulative counts. Native and intact peer winners correct. L stays original, LX selects the peer. Blocking X restores L and keeping X preserves LX. X alone, LD, LO and both initial rotations stay original. Both rotated block controls and letter reset preserve LX and both rotated keep controls preserve L. Both backgrounds on the same rows. This stringent conjunction is descriptive, not a new success criterion.",
    "states": list(CUBE),
    "required": list(NEED),
}


def patterns(w, base, peer):
    check(np.all(base != peer), "ambiguous labels")
    out = np.full(len(base), "other", dtype="<U5")
    for need in NEED:
        ok = np.ones(len(base), dtype=bool)
        for key in CUBE:
            cols = set() if key == "base" else set(key)
            ok &= w[key] == (peer if set(need) <= cols else base)
        check(not np.any(ok & (out != "other")), "patterns overlap")
        out[ok] = need
    return out


def steps(w, base, peer, cut):
    changed = w["l" + cut] == peer
    prefix = cut + "."
    conditions = [
        (w["base"] == base) & (w["intact"] == peer),
        (w["l"] == base) & changed,
        (w[prefix + "block"] == base) & (w[prefix + "keep"] == peer),
        np.logical_and.reduce(
            [w[k] == base for k in (cut, "ld", "lo", prefix + "n0", prefix + "n1")]
        ),
        np.logical_and.reduce(
            [w[prefix + k] == peer for k in ("near", "block0", "block1")]
        )
        & (w[prefix + "keep0"] == base)
        & (w[prefix + "keep1"] == base),
    ]
    return np.logical_and.accumulate(np.stack(conditions), axis=0)


def summarize(tabs, paths):
    n = len(tabs[0])

    def counts(values):
        return {k: int((values == k).sum()) for k in (*NEED, "other")}

    same = np.where(tabs[0] == tabs[1], tabs[0], "other")
    return {
        "n": n,
        "live": counts(tabs[0]),
        "fixed": counts(tabs[1]),
        "both": counts(same),
        "different_pattern_categories": int((tabs[0] != tabs[1]).sum()),
        "cumulative_both": {
            c: (paths[0][c] & paths[1][c]).sum(1).tolist() for c in p.CUTS
        },
    }


def panel(z, rows, slot, direction):
    # Selecting AB only breaks adjacency. Resolve peer labels and scores before filtering.
    keep = [
        i
        for i, r in enumerate(rows)
        if r["slot"] == slot and r["mask"] % 2 == direction
    ]
    check(len(keep) == 384, "missing receivers")
    ix = np.array(keep)
    base = np.array([r["prompt_gold"] for r in rows])
    y = base[ix]
    peer = base[ix ^ 1]
    tables = []
    paths = []
    for suffix in ("", ".fixed"):
        w = {k: WIN(z[k + suffix][ix]) for k in p.ARMS}
        w["base"] = WIN(z["base"][ix])
        w["intact"] = WIN(z["base"][ix ^ 1])
        tables.append(patterns(w, y, peer))
        paths.append({cut: steps(w, y, peer, cut) for cut in p.CUTS})
    return summarize(tables, paths)


def study(root, group):
    rows, scores, checks = zip(
        *(d.half(root, seed) for seed in p.COHORTS[group]), strict=True
    )
    z = dict(zip(p.KEYS, np.concatenate(scores, axis=1), strict=True))
    return {
        "sources": lab_plan.digest(checks),
        "panels": {
            str(slot + 1) + "-" + orientation: panel(z, rows[0] + rows[1], slot, bit)
            for slot in (0, 1)
            for bit, orientation in enumerate(("AB", "BA"))
        },
    }


def report(root=p.ROOT):
    check(preflight.read(root / "span-joint-plan.json") == PROTOCOL, "plan")
    d.gate(root)
    return {k: study(root, k) for k in p.COHORTS}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
