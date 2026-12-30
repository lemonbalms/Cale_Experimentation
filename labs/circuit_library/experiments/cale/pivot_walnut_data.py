"""Verify the frozen model, every conditional control and the full output inventory."""

from types import SimpleNamespace

import numpy as np

from experiments.cale import pivot_pecan_data as old
from experiments.cale import pivot_walnut as p
from experiments.cale.causal_stats import check

prior = old.prior
TOKENS = [
    "88e9d8e25c76f92527136d501dd53eab50cba8f7ca3605762426f6dec13eb986",
    "4c1c6c9935f6938455872603ea5a5f84a9f40ba8bbe59760311ec14fad771d23",
    "e62578fc552cac4bd813378f6cd64023a011047b3214fef9bb49ad99d321ed4b",
]
MIX_EDGES = {
    f"{k}.m{a}{b}": (f"{k}.m{a}", f"{k}.m{b}") for k in p.MIXED for a, b in p.MIX_EDGES
}
LABELS = (*p.LABELS, *(f"{k}.{v}" for k in p.EDGES for v in p.NULLS))
KEYS = {
    "host",
    *(f"{k}.{c}" for k in LABELS for c in p.CORNERS),
    *(f"{k}.m{i}" for k in p.MIXED for i in p.MIX),
    *(f"{k}.{v}" for k in MIX_EDGES for v in p.NULLS),
    *(f"reader.{v}.{k}" for k in p.READER for v in p.VARIANTS),
}


def validate(r, i):
    check(
        set(r)
        == {
            "axis",
            "matrices",
            "down",
            "restored",
            "native",
            "rival",
            "routes",
            "scores",
        }
        and all(r[k] == v for k, v in prior.prev.prior.FROZEN.items())
        and r["down"] == prior.prev.ORIGINAL["down"]
        and tuple(r["scores"]) == p.ARMS
        and set(r["routes"]) == {"cube"},
        "same model",
    )
    for v in r["scores"].values():
        prior.turns.base.r.screen.validate(v)
    cube = r["routes"]["cube"]
    s = cube["scores"]
    check(
        set(cube) == {"scores", "controls", "streams", "mixed", "reader"}
        and not cube["controls"]
        and set(s) == KEYS
        and set(cube["streams"]) == set(p.EDGES)
        and set(cube["mixed"]) == set(MIX_EDGES),
        "complete grid",
    )
    check(
        all(s["H." + c] == s["host"] for c in p.CORNERS)
        and all(s[k + ".m7"] == s[k + ".skip"] for k in p.MIXED),
        "native endpoints",
    )
    for name, d in cube["streams"].items():
        g = prior.turns.validate_gram(d, (64, 4))
        a, b, part = p.EDGES[name]
        fixed = [1, 3] if part in ("P", "R") else [0, 1, 2]
        check(not g[:, fixed].any(), "held streams")
        for j, tag in enumerate(p.VARIANTS):
            keep = g[:, :, j, j].sum(1) == 0
            if keep.any():
                for c in p.CORNERS:
                    target = b if j == 0 else name + "." + tag
                    check(
                        np.array_equal(
                            np.array(s[target + "." + c])[keep],
                            np.array(s[a + "." + c])[keep],
                        ),
                        "stationary input",
                    )
    for key, d in cube["mixed"].items():
        g = prior.turns.validate_gram(d, (64,))
        a, b = MIX_EDGES[key]
        for j, tag in enumerate(p.VARIANTS):
            keep = g[:, j, j] == 0
            if keep.any():
                target = b if not j else key + "." + tag
                check(
                    np.array_equal(np.array(s[target])[keep], np.array(s[a])[keep]),
                    "stationary mixer",
                )
    prior.turns.validate_gram(cube["reader"]["gram"], ())
    check(
        all(np.isfinite(cube["reader"][k]) for k in ("before", "after")),
        "reader coefficient",
    )


def load(root):
    adapter = SimpleNamespace(
        PRIOR=p.PRIOR,
        NATIVE=p.NATIVE,
        pairs=p.pairs,
        spec=p.spec,
        columns=lambda i: [],
    )
    jobs, meta = prior.load(
        root, plan=adapter, key="walnut", number=537, validator=validate, tokens=TOKENS
    )
    del meta["columns"]
    readers = {}
    for i, pair in [(0, "AC"), (16, "BD")]:
        value = jobs[0][i]["routes"]["cube"]["reader"]
        check(
            all(
                row["routes"]["cube"]["reader"] == value
                for job in jobs
                for row in job[i : i + 16]
            ),
            "constant reader",
        )
        readers[pair] = value
    return jobs, {**meta, "readers": readers}


def dose(grams, part):
    if part != "mixed":
        return old.dose(grams, "core" if part in ("P", "R") else "three")
    check(grams.shape == (96, 2, 3, 3), "mixed geometry")
    ratios, cosines, zero = [], [], []
    for j in range(3):
        for side in range(2):
            g = grams[j::3, side].sum(0)
            norm = np.sqrt(g.diagonal())
            if min(norm) <= 0:
                zero.append([j, side])
                continue
            ratios.extend(norm[1:] / norm[0])
            cosines.extend(abs(g[0, 1:] / (norm[0] * norm[1:])))
    lo, hi, c = (
        float(min(ratios, default=0)),
        float(max(ratios, default=0)),
        float(max(cosines, default=0)),
    )
    return {
        "low": lo,
        "high": hi,
        "cos": c,
        "zero": zero,
        "matched": not zero and lo >= 0.95 and hi <= 1.05 and c <= 0.05,
    }


def frame(jobs, i):
    panel = p.PANELS[i // 8]
    truth, base = prior.context(jobs, i, "cube", plan=p, edges=())

    def read(*keys):
        return prior.read(jobs, i, "routes", "cube", *keys, plan=p)

    geo = {k: dose(read("streams", k), part) for k, (_, _, part) in p.EDGES.items()}
    geo.update({k: dose(read("mixed", k), "mixed") for k in MIX_EDGES})
    sides = [{}, {}]
    for k in sorted(KEYS):
        raw = read("scores", k)
        for j, c in enumerate(panel[:2]):
            sides[j][k] = old.measure(raw[:, j], truth[:, j], ord(c) - 33)
    return base["baseline"], geo, sides
