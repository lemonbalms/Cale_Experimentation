"""Paired factorial attribution for the transported rival signal on five-item lists."""

import json
import re

import numpy as np

from experiments.cale import pivot_dispatch as p
from experiments.cale import pivot_dispatch_gate as gate
from experiments.cale import pivot_quartet_report as q
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

ARMS = (*p.ARMS, "natural")
TYPES = ("target", "control")


def validate_row(row, *, live_replicas=True):
    e = row["endpoints"]
    check(
        len(e) == 6
        and all(re.fullmatch("[a-f0-9]{64}", x) for x in e)
        and e[0] == e[3] == e[5]
        and e[1] == e[4]
        and len(set(e)) == 3,
        "projection restoration",
    )
    for v in row["scores"].values():
        check(
            v[:4] == v[52:56] == v[60:64]
            and v[36:40] == v[56:60]
            and (not live_replicas or v[36:44] == v[44:52]),
            "repair mismatch",
        )
    check([a[0] for a in row["routes"]] == list(range(34, 40)), "routing layers")


def read(root, shift, *, study=p, key="dispatch"):
    rows, hashes, weights, fit, sentinel = q.base.read(
        root, study=study.Study(shift), key=key, width=2
    )
    prev = p.preflight.read(p.ROOT / "pivot-carry.json")
    fp = {}
    ref = q.base.raw.read(p.ROOT / "pivot-350/carry-0.json", fp)
    check(
        fp.items() <= prev["hashes"]["target"].items()
        and weights == ref["weights"]
        and fit == ref["fit"]
        and sentinel == ref["natural"][:4],
        "legacy reference",
    )
    for r in rows:
        validate_row(r, live_replicas=key == "dispatch")
    return rows, hashes


def geometry(rows):
    m = np.array([[rec[1] for rec in r["reads"]] for r in rows])
    check(
        m.shape == (96, 6, 16, 2, 2, 3)
        and np.isfinite(m).all()
        and not m[..., [0, 2]].any()
        and (m[..., 1] > 0).all(),
        "filter",
    )
    seed = np.array([r["seed"] for r in rows])
    check(
        seed.shape == (96, 2, 4) and np.isfinite(seed).all() and (seed >= 0).all(),
        "seeds",
    )
    data = np.array([[a[1] for a in r["routes"]] for r in rows])
    check(
        data.shape == (96, 6, 2, 4, 3)
        and np.isfinite(data).all()
        and (data >= 0).all(),
        "routes",
    )
    n = data[..., 0]
    check(
        (n <= 8).all() and (n == np.rint(n)).all() and (data[..., 1] <= 2.03).all(),
        "expert counts or weights",
    )
    updates = np.array([[a[2] for a in r["routes"]] for r in rows])
    check(
        updates.shape == (96, 6, 10, 4)
        and np.isfinite(updates).all()
        and (updates >= 0).all()
        and not updates[:, :, [0, 4]].any(),
        "fixed writes",
    )
    return {
        "missing": int((seed <= 0).sum()),
        "seed": seed.mean((0, 2)).tolist(),
        "changed_set": (n > 0).sum((0, 3)).tolist(),
        "mean_profile": data.mean((0, 3)).tolist(),
        "mean_writes": updates.mean((0, 3)).tolist(),
    }


def response(a, slot):
    # a[shift] is ordered by recipient and by the three cyclic rivals.
    # Integer sum over 12 choices, scaled by 24 for display.
    total = 0
    for shift in (1, 2, 3):
        v = a[shift]
        x = v[:, slot, :, 1:] - v[:, 0, :, 1:]
        total = total + 3 * x[:, :, shift - 1] - x.sum(-1)
    return total


def contrasts(d):
    fixed, route, x, both, live = [d[k] for k in p.PATHS]
    return {
        "fixed": fixed,
        "both": both,
        "live": live,
        **{
            k + sign: s * v
            for k, v in {
                "route.alone": route - fixed,
                "route.after": both - x,
                "input.alone": x - fixed,
                "input.after": both - route,
                "input_over_route": x - route,
                "interaction": both - x - route + fixed,
                "routed": both - fixed,
                "amplification": live - fixed,
                "shared_and_gain": live - both,
            }.items()
            for sign, s in ((".up", 1), (".down", -1))
        },
    }


def terms(data, *, study=p, effects=contrasts, count=84):
    tests = {}
    rows = {}
    for metric, k in (("margin", "scores"), ("wins", "wins")):
        raw = {j: x[k] for j, x in data.items()}
        parts = {}
        rows[metric] = {}
        for name in TYPES:
            d = {
                key: response(raw, study.I[name + "." + key]).sum(-1)
                for key in study.PATHS
            }
            rows[metric][name] = {k: (v / 24).tolist() for k, v in d.items()}
            parts[name] = effects(
                {k: v / 24 if metric == "margin" else v for k, v in d.items()}
            )
        for key, a in parts["target"].items():
            tests[key + "." + metric] = (a, 0)
            tests[key + ".adjusted." + metric] = (a - parts["control"][key], 0)
    check(len(tests) == count and 2 * len(tests) <= study.FAMILY, "multiplicity")
    return tests, rows


def verdict(ok, tests):
    result = {"valid": ok}
    for metric in ("margin", "wins"):

        def accept(k, metric=metric):
            return (
                tests[k + "." + metric]["pass"]
                and tests[k + ".adjusted." + metric]["pass"]
            )

        live = ok and accept("live")
        amp = live and accept("amplification.up")
        block = amp and accept("both") and accept("routed.up")
        effects = {
            "live": live,
            "fixed": live and accept("fixed"),
            "amplification": amp,
            "routed": block,
        }
        for sign in ("up", "down"):
            for k in ("input", "route"):
                effects[k + "." + sign] = (
                    block
                    and accept(k + ".alone." + sign)
                    and accept(k + ".after." + sign)
                )
            effects["interaction." + sign] = block and accept("interaction." + sign)
            effects["shared_and_gain." + sign] = amp and accept(
                "shared_and_gain." + sign
            )
        effects["input_larger"] = effects["input.up"] and accept("input_over_route.up")
        effects["route_larger"] = effects["route.up"] and accept(
            "input_over_route.down"
        )
        result.update({k + "." + metric: v for k, v in effects.items()})
    return result


def grade(words, inputs, pilot, *, study, effects, count, decide):
    data = {}
    audit = {}
    for shift, rows in inputs.items():
        x = q.decode(words, rows, "last")
        data[shift] = x
        gates = {}
        for key, i in (("clean", 0), ("natural", 16)):
            gates[key] = [
                q.gates.grade_pair(
                    {
                        "native": x["won"][:, i, None, j : j + 2],
                        "gap": x["gap"][:, i, None, j : j + 2],
                    },
                    0,
                )
                for j in (0, 2)
            ]
        audit[str(shift)] = {
            "gate": gates,
            "geometry": geometry(rows),
            "scores": {
                key: {
                    "correct": int(x["won"][:, i].sum()),
                    "ties": int(x["ties"][:, i].sum()),
                    "gap": float(x["gap"][:, i].mean()),
                    "rival_wins": int(x["wins"][:, i, :, 1:].sum()),
                }
                for i, key in enumerate((*study.ARMS, "natural"))
            },
        }
    ok = pilot and all(
        not m["geometry"]["missing"]
        and all(g["pass"] for gs in m["gate"].values() for g in gs)
        for m in audit.values()
    )
    t, rows = terms(data, study=study, effects=effects, count=count)
    tests = trio_stats.evaluate(t, family=study.FAMILY)
    return {
        "audit": audit,
        "prefixes": rows,
        "tests": tests,
        "verdict": decide(ok, tests),
    }


def evaluate(root, *, study, key, effects, count, decide):
    pilot = gate.eligibility(root)
    raw = {k: read(root, k, study=study, key=key) for k in study.GROUPS}
    mismatch = {}
    for label, j in (("natural", 16), ("clean", 0)):
        mismatch[label] = [
            i
            for i in range(192)
            if any(
                raw[1][0][i]["scores"][k][4 * j : 4 * j + 4]
                != raw[s][0][i]["scores"][k][4 * j : 4 * j + 4]
                for k in q.base.KEYS
                for s in (2, 3)
            )
        ]
    check(
        not mismatch["natural"]
        and all(
            len({raw[s][0][i]["endpoints"][0] for s in raw}) == 1 for i in range(192)
        ),
        "original drift",
    )
    cohorts = {
        key: grade(
            words,
            {s: r[0][96 * i : 96 * (i + 1)] for s, r in raw.items()},
            pilot["pass"],
            study=study,
            effects=effects,
            count=count,
            decide=decide,
        )
        for i, (key, words) in enumerate(
            zip(("A", "B"), study.PLAN["panels"][1:], strict=True)
        )
    }
    return {
        "pilot": pilot,
        "plan": study.frozen()["plan"],
        "family": study.FAMILY,
        "hashes": {str(k): v[1] for k, v in raw.items()},
        "mismatch": mismatch,
        "cohorts": cohorts,
        "win_denominator": 24,
        "repeated": {
            k: all(c["verdict"][k] for c in cohorts.values())
            for k in cohorts["A"]["verdict"]
        },
    }


def main(root=p.ROOT):
    return evaluate(
        root, study=p, key="dispatch", effects=contrasts, count=84, decide=verdict
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
