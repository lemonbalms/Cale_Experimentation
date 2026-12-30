"""Read native decisions, score gaps and independently dose-check each stream."""

from types import SimpleNamespace

import numpy as np

from experiments.cale import pivot_pecan as p
from experiments.cale import pivot_plum_data as prior
from experiments.cale.causal_stats import check

TOKENS = [
    "ae117d9cc11cec83643cfcb879e1f63ee2c7ee1f1df6d286e9d6496ceda70fbf",
    "e6731f4e832d70827b37358ee49cbb0a07f95aaa82ff992c826609c8bc40e3c8",
    "7ad11eb44529b4be3afa475da9fef7cbfb2b2ca18e7a170c3c199a163ea12106",
]
MIX = tuple(f"m{k}" for k in range(1, 7))


def names(path):
    keys = {"host", *(f"{v}.{k}" for v in p.VARIANTS for k in p.CORNERS)}
    if path in p.MIXED:
        keys.update(f"{v}.{k}" for v in p.VARIANTS for k in MIX)
        keys.update(f"reader.{v}.{k}" for v in p.VARIANTS for k in p.STATES)
    return keys


def validate_route(name, route):
    mixed = name in p.MIXED
    s = route["scores"]
    check(
        set(route)
        == {"scores", "controls", "streams"} | ({"reader"} if mixed else set())
        and not route["controls"]
        and set(s) == names(name),
        "path inventory",
    )
    streams = prior.turns.validate_gram(route["streams"], (64, 4))
    for j in range(4):
        if str(j) not in p.PATHS[name]:
            check(not streams[:, j].any(), "unchanged stream")
    if mixed:
        reader = route["reader"]
        prior.turns.validate_gram(reader["gram"], ())
        check(
            abs(reader["before"]) > 0 and np.isfinite(reader["after"]),
            "projected coefficient",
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
        and tuple(r["routes"]) == tuple(p.PATHS),
        "same model",
    )
    for v in r["scores"].values():
        prior.turns.base.r.screen.validate(v)
    for name, z in r["routes"].items():
        validate_route(name, z)
    routes = r["routes"]
    for k in p.CORNERS:
        key = "actual." + k
        check(
            routes["rest"]["scores"][key] == routes["cut"]["scores"][key],
            "same complement",
        )
    check(routes["core"]["reader"] == routes["full"]["reader"], "one reader")


def load(root):
    adapter = SimpleNamespace(
        PRIOR=p.PRIOR,
        NATIVE=p.NATIVE,
        pairs=p.pairs,
        spec=p.spec,
        columns=lambda i: [],
    )
    jobs, meta = prior.load(
        root, plan=adapter, key="pecan", number=533, validator=validate, tokens=TOKENS
    )
    del meta["columns"]
    readers = {}
    for i, pair in [(0, "AC"), (16, "BD")]:
        value = jobs[0][i]["routes"]["core"]["reader"]
        check(
            all(
                row["routes"]["core"]["reader"] == value
                for job in jobs
                for row in job[i : i + 16]
            ),
            "constant reader",
        )
        readers[pair] = value
    return jobs, {**meta, "readers": readers}


def dose(grams, path):
    check(grams.shape == (96, 2, 4, 3, 3), "four streams")
    ratios, cosines, zero = [], [], []
    for side in range(2):
        for job in range(3):
            bank = grams[job::3, side].sum(0)
            for j, m in enumerate([*bank, bank.sum(0)]):
                if j < 4 and str(j) not in p.PATHS[path]:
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


def parameter(reader):
    gram = np.array(reader["gram"])
    lengths = np.sqrt(np.diag(gram))
    if min(lengths) <= 0:
        return False
    return bool(
        max(abs(lengths[1:] / lengths[0] - 1)) <= 0.05
        and max(abs(gram[0, 1:] / (lengths[0] * lengths[1:]))) <= 0.05
    )


def measure(y, truth, end):
    from experiments.cale.pivot_quince_data import metrics

    _, margin, correct, strict, gap = metrics(y, truth, end).T
    unique = y[:, 7] > y[:, 8]
    other = (end - 32) ^ 2
    peer = unique & (y[:, 5] == other + 32)
    check(np.array_equal(strict, unique & correct.astype(bool)), "strict winner")
    return np.column_stack((strict, margin, peer, gap, correct, ~unique, y[:, 5]))


def frame(jobs, i):
    panel = p.PANELS[i // 8]
    truth, base = prior.context(jobs, i, "core", plan=p, edges=())
    sides = [{}, {}]
    geometry = {}
    for path in p.PATHS:

        def read(*keys, path=path):
            return prior.read(jobs, i, "routes", path, *keys, plan=p)

        geometry[path] = dose(read("streams"), path)
        scores = {k: read("scores", k) for k in sorted(names(path))}
        for j, c in enumerate(panel[:2]):
            sides[j][path] = {
                k: measure(y[:, j], truth[:, j], ord(c) - 33) for k, y in scores.items()
            }
    return base["baseline"], geometry, sides
