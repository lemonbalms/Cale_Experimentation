"""Counterbalance the two source letters with fixed recipient questions and weights."""

import json

import numpy as np

from experiments.cale import pivot_foreign_report as f
from experiments.cale import pivot_permute as p
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

ARMS = (*p.ARMS, "natural", "alternate-natural")
order = f.order


def read(root):
    hashes = {}
    rows = [None] * 384
    ref = f.preflight_layers(root)
    for j in range(3):
        obj = order.raw.read(root / f"pivot-322/permute-{j}.json", hashes)
        check(
            {k: v for k, v in obj.items() if k not in ("scores", "natural")}
            == p.metadata(j),
            "pair identity",
        )
        check(len(obj["scores"]) == 128 and len(obj["natural"]) == 16, "shard size")
        for k, row in enumerate(obj["scores"]):
            check(row.get("weights") == (ref if k == 0 else None), "weight identity")
            n, i = divmod(k, 32)
            raw = row["scores"]
            check(
                set(raw) == {"top", "values", "letters"}
                and all(len(v) == 64 for v in raw.values()),
                "arm size",
            )
            for key, batch in raw.items():
                for name in p.REPAIRS:
                    start = p.I[name] * 4
                    check(batch[start : start + 4] == batch[:4], "nonidentical repair")
                for side in range(4):
                    natural = obj["natural"][n * 4 + side]
                    check(
                        set(natural) == set(raw) and len(natural[key]) == 64,
                        "natural size",
                    )
                    batch.extend(natural[key][2 * i : 2 * i + 2])
            rows[3 * k + j] = row
    return rows, hashes, ref


def decode(pairs, rows, role, order_name):
    words = [pair[role] for pair in pairs]
    alt = [p.change(w, order_name) for w in words]
    partners = [pair[1 - role] for pair in pairs]
    out = {}
    for j in range(0, len(ARMS), 4):
        idx = [
            4 * min(k, len(ARMS) - 1) + role * 2 + t
            for k in range(j, j + 4)
            for t in range(2)
        ]
        records = [
            {key: [v[h] for h in idx] for key, v in r["scores"].items()} for r in rows
        ]
        standard = order.raw.array(words, records)
        perm = order.raw.array(alt, records)
        donor = order.raw.array(partners, records)
        for pos, arm in enumerate(ARMS[j : j + 4]):
            scores = perm if arm in ("alternative", "alternate-natural") else standard
            x = {k: v[:, pos] for k, v in scores.items()}
            for i, name in enumerate(("left", "right")):
                for field, key, other in (
                    ("", "native", "other"),
                    ("_gap", "gap", "target_gap"),
                ):
                    x[name + field] = np.column_stack(
                        [donor[key if t == i else other][:, pos, t] for t in (0, 1)]
                    )
            out[arm] = x
    return out


def terms(data):
    tests = {}
    for k, roles in data.items():
        for role, x in enumerate(roles):
            for t in (0, 1):
                for i, op in enumerate(p.OPS):
                    target = p.target(op, k)
                    for metric, field in (("wins", "native"), ("margin", "gap")):
                        pref = f"{k}.{role}.{t}.{op}."

                        def add(label, d, pref=pref, metric=metric):
                            tests[pref + label + "." + metric] = (d, 0)

                        names = [
                            name + ("_gap" if metric == "margin" else "")
                            for name in ("left", "right")
                        ]
                        for label, key, sign in (
                            ("loss", field, -1),
                            ("gain", names[target], 1),
                        ):
                            y = {a: sign * v[key][:, t] for a, v in x.items()}
                            swap = y[op + ".swap"]
                            for a in ("clean", "natural"):
                                add(label + "." + a, swap - y[a])
                            add(
                                label + ".matched",
                                swap - np.maximum(y[op + ".move"], y[op + ".rotate"]),
                            )
                        rival = names[1 - target]
                        add(
                            "prefer",
                            swap
                            - y["clean"]
                            - (x[op + ".swap"][rival][:, t] - x["clean"][rival][:, t]),
                        )
                        add("cue", swap - y[p.OPS[i ^ 1] + ".swap"])
                        if k == "ends":
                            add("reassign", swap - y[p.OPS[i ^ 2] + ".swap"])
    check(len(tests) == 544, "test count")
    return tests


def verdict(gates, checks, tests):
    out = {}
    for t in (0, 1):
        for k in p.ORDERS:
            eligible = all(a["pass"] for role in gates[k] for a in role.values())
            for op in p.OPS:
                ok = eligible
                for role in range(2):
                    ok &= checks[k][role][t][op]["pass"]
                    name = f"{k}.{role}.{t}.{op}."
                    relevant = [
                        v["pass"] for n, v in tests.items() if n.startswith(name)
                    ]
                    check(
                        len(relevant) == (18 if k == "ends" else 16),
                        "missing contrasts",
                    )
                    ok &= all(relevant)
                out[f"{t}.{k}.{op}"] = bool(ok)
        for cue in ("first", "last"):
            out[f"{t}.bound.{cue}"] = all(
                out[f"{t}.{k}.{a}.{cue}"]
                for k in p.ORDERS
                for a in ("original", "changed")
            )
        out[f"{t}.both"] = out[f"{t}.bound.first"] and out[f"{t}.bound.last"]
    return out


def joint(x, t, k):
    ok = (x["clean"]["native"][:, t] > 0) & (x["natural"]["native"][:, t] > 0)
    sets = {}
    for op in p.OPS:
        target = ("left", "right")[p.target(op, k)]
        v = ok & (x[op + ".swap"][target][:, t] > 0)
        for ctrl in ("move", "rotate"):
            v &= x[op + "." + ctrl]["native"][:, t] > 0
        sets[op] = set(np.flatnonzero(v).tolist())
    return {
        cue: sorted(sets["original." + cue] & sets["changed." + cue])
        for cue in ("first", "last")
    }


def grade(pairs, rows):
    data = {}
    checks = {}
    gates = {}
    outcomes = {}
    for j, k in enumerate(p.ORDERS):
        block = rows[96 * j : 96 * (j + 1)]
        measured = f.audit(block)
        checks[k] = [
            [dict(zip(p.OPS, m.values(), strict=True)) for m in role]
            for role in measured
        ]
        data[k] = [decode(pairs, block, r, k) for r in (0, 1)]
        gates[k] = [
            {
                a: order.pair.gate(x[a])
                for a in ("natural", "clean", "alternative", "alternate-natural")
            }
            for x in data[k]
        ]
        outcomes[k] = [[joint(x, t, k) for t in (0, 1)] for x in data[k]]
    tests = trio_stats.evaluate(terms(data), family=p.FAMILY)
    return {
        "tests": tests,
        "gate": gates,
        "audit": checks,
        "verdict": verdict(gates, checks, tests),
        "scores": {k: [order.pair.rr.summarize(x) for x in v] for k, v in data.items()},
        "paired": outcomes,
    }


def main(root=p.ROOT):
    rows, hashes, layers = read(root)
    cohorts = {
        g: grade(pairs, rows[192 * i : 192 * (i + 1)])
        for i, (g, pairs) in enumerate(zip(p.GROUPS, p.panels(), strict=True))
    }
    replicated = {
        k: all(c["verdict"][k] for c in cohorts.values())
        for k in cohorts["322"]["verdict"]
    }
    return {
        "plan": p.frozen()["plan"],
        "hashes": hashes,
        "layers": layers,
        "cohorts": cohorts,
        "replicated": replicated,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
