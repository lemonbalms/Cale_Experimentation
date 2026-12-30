"""Read native decisions, score gaps and independently dose-check each stream."""

from types import SimpleNamespace

import numpy as np

from experiments.cale import pivot_plum_data as prior
from experiments.cale import pivot_quince as p
from experiments.cale.causal_stats import check

TOKENS = [
    "863ee8688ae79056e0b4fc0ffcb6d585708782261280dc9dd1a3cb732aa3eb80",
    "1f863b29f874f614fa2d3b6b48c10303ea28ccf38cb95249579e84b8a27dfb9e",
    "ef6fab0ae6052f283b575df4f5691b55ce13de458996d7d23e5a7a1cd1fce3d5",
]
NAMES = {"host", "source", *(t + "." + s for t in p.VARIANTS for s in p.STATES)}


def validate_route(name, route):
    s = route["scores"]
    check(
        set(route) == {"scores", "streams", "controls"}
        and not route["controls"]
        and set(s) == NAMES
        and s["actual.full"] == s["host"],
        "path restoration",
    )
    streams = prior.turns.validate_gram(route["streams"], (64, 4))
    if name == "skip":
        check(not streams[:, 1].any(), "unchanged residual one")
    for j, t in enumerate(p.VARIANTS):
        same = streams[:, :, j, j].sum(1) == 0
        for state in p.STATES:
            check(
                np.array_equal(
                    np.array(s[t + "." + state])[same], np.array(s["source"])[same]
                ),
                "zero displacement",
            )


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
        and tuple(r["routes"]) == p.PATHS,
        "same model",
    )
    for v in r["scores"].values():
        prior.turns.base.r.screen.validate(v)
    for name, z in r["routes"].items():
        validate_route(name, z)


def load(root):
    adapter = SimpleNamespace(
        PRIOR=p.PRIOR,
        NATIVE=p.NATIVE,
        pairs=p.pairs,
        spec=p.spec,
        columns=lambda i: [p.COLUMNS[p.PANELS[i // 8][:2]]],
    )
    return prior.load(
        root, plan=adapter, key="quince", number=529, validator=validate, tokens=TOKENS
    )


def dose(grams, path):
    check(grams.shape == (96, 2, 4, 3, 3), "four streams")
    ratios, cosines, zero = [], [], []
    for side in range(2):
        for job in range(3):
            bank = grams[job::3, side].sum(0)
            for j, m in enumerate([*bank, bank.sum(0)]):
                if path == "skip" and j == 1:
                    check(not m.any(), "unmoved stream")
                    continue
                norms = np.sqrt(np.diag(m))
                if min(norms) <= 0:
                    zero.append([job, side, j])
                    continue
                ratios.extend(norms[1:] / norms[0])
                cosines.extend(abs(m[0, 1:] / (norms[0] * norms[1:])))
    lo, hi, cos = (
        float(min(ratios, default=0)),
        float(max(ratios, default=0)),
        float(max(cosines, default=0)),
    )
    return {
        "low": lo,
        "high": hi,
        "cos": cos,
        "zero": zero,
        "matched": not zero and lo >= 0.95 and hi <= 1.05 and cos <= 0.05,
    }


def metrics(z, truth, end):
    target = np.take_along_axis(z, np.minimum(4, truth - 32)[..., None], axis=-1)[
        ..., 0
    ]
    correct = truth == z[..., 5]
    lead = target - np.where(correct, z[..., 8], z[..., 7])
    check(((lead == 0) | ((lead > 0) == correct)).all(), "rank consistency")
    fixed = target - z[..., 9]
    key = end - 32
    ending = z[..., key] - z[..., key ^ 2]
    return np.stack((fixed, lead, correct, lead > 0, ending), -1)


def frame(jobs, i):
    panel = p.PANELS[i // 8]
    truth, base = prior.context(jobs, i, "scalar", plan=p, edges=())
    result = {}
    for name in p.PATHS:

        def read(*keys, name=name):
            return prior.read(jobs, i, "routes", name, *keys, plan=p)

        geo = dose(read("streams"), name)
        scores = {k: read("scores", k) for k in sorted(NAMES)}
        sides = []
        for j, c in enumerate(panel[:2]):
            vectors = {}
            for k, z in scores.items():
                y = z[:, j]
                values = metrics(y, truth[:, j], ord(c) - 33)
                vectors[k] = np.column_stack((values, y[:, 5]))
            check(
                np.array_equal(vectors["host"][:, 0], vectors["host"][:, 1]),
                "frozen rival",
            )
            sides.append(vectors)
        result[name] = (geo, sides)
    return base["baseline"], result
