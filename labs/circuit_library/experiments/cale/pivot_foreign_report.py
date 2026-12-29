"""Retain both roles, both native layouts and all signed destinations of each intervention."""

import json

import numpy as np

from experiments.cale import pivot_foreign as p
from experiments.cale import pivot_order_report as order
from experiments.cale import pivot_splice_report as splice
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

LABELS = {
    "loss": ("native", "gap", -1),
    "own": ("other", "target_gap", 1),
    "donor": ("donor", "donor_gap", 1),
    "same": ("same", "same_gap", 1),
}
ARMS = (*p.ARMS, "natural")


def read(root):
    p.selection()
    hashes = {}
    rows = [None] * 384
    ref = preflight_layers(root)
    for j in range(3):
        file = root / f"pivot-320/foreign-{j}.json"
        obj = order.raw.read(file, hashes)
        check(
            {k: v for k, v in obj.items() if k not in ("scores", "natural")}
            == p.metadata(j),
            "pair identity",
        )
        check(len(obj["scores"]) == 128 and len(obj["natural"]) == 8, "shard size")
        for k, row in enumerate(obj["scores"]):
            check(row.get("weights") == (ref if k == 0 else None), "weight identity")
            n, i = divmod(k, 32)
            raw = row["scores"]
            check(
                set(raw) == {"top", "values", "letters"}
                and all(len(v) == 64 for v in raw.values()),
                "arm size",
            )
            for key, batch in zip(raw.keys(), raw.values(), strict=True):
                for name in p.REPAIRS:
                    start = p.I[name] * 4
                    check(batch[start : start + 4] == batch[:4], "nonidentical repair")
                for side in range(2):
                    natural = obj["natural"][n * 2 + side]
                    check(
                        set(natural) == set(raw) and len(natural[key]) == 64,
                        "natural size",
                    )
                    batch.extend(natural[key][2 * i : 2 * i + 2])
            rows[3 * k + j] = row
    return rows, hashes, ref


def preflight_layers(root):
    src = p.preflight.read(root / "pivot-tap.json")["weights"]["layers"]
    check(splice.tap.filters(src), "filter audits")
    return [[l, {k: v[k] for k in ("base", "lag0", "lag1", "restore")}] for l, v in src]


def audit(rows):
    check(
        len(rows) == 96
        and all(
            [z[0] for z in r["reads"]] == list(p.LAYERS)
            and all(len(z) == 3 for z in r["reads"])
            for r in rows
        ),
        "layers",
    )
    change = np.array([[a[1] for a in row["reads"]] for row in rows])
    controls = np.array([[a[2] for a in row["reads"]] for row in rows])
    check(
        change.shape == (96, 6, 6, 2, 2)
        and controls.shape == (96, 6, 4, 2, 2, 2, 4)
        and np.isfinite(change).all()
        and (change >= 0).all(),
        "dose shapes",
    )
    check(
        all(
            np.array_equal(controls[:, :, :, u, :, :, 0], change[:, :, :4])
            for u in range(2)
        ),
        "energy pairing",
    )
    check((change > 0).any(1).all(), "inactive manipulation")
    return [
        [
            {
                k: splice.controls(controls[:, :, i, :, role, t])
                for i, k in enumerate(p.OPS)
            }
            for t in range(2)
        ]
        for role in range(2)
    ]


def decode(pairs, rows, role):
    # Label targets once from each list. The same logits must support all metrics.
    own = [pair[role] for pair in pairs]
    other = [pair[1 - role] for pair in pairs]
    check(
        all(set(x).isdisjoint(y) for x, y in zip(own, other, strict=True)),
        "letter collision",
    )
    out = {}
    for j in range(0, 20, 4):
        idx = [4 * min(k, 16) + role * 2 + t for k in range(j, j + 4) for t in range(2)]
        blocks = [
            {name: [v[h] for h in idx] for name, v in r["scores"].items()} for r in rows
        ]
        a = order.raw.array(own, blocks)
        b = order.raw.array(other, blocks)
        for pos, arm in enumerate(ARMS[j : j + 4]):
            out[arm] = {k: v[:, pos] for k, v in a.items()} | {
                new: b[old][:, pos]
                for new, old in (
                    ("donor", "other"),
                    ("donor_gap", "target_gap"),
                    ("same", "native"),
                    ("same_gap", "gap"),
                )
            }
    return out


def terms(data):
    tests = {}
    for fmt, roles in data.items():
        for role, x in enumerate(roles):
            for t in (0, 1):
                for i, m in enumerate(("wins", "margin")):

                    def add(label, d, fmt=fmt, t=t, role=role, m=m):
                        tests[f"{fmt}.{role}.{t}.{label}.{m}"] = (d, 0)

                    values = {}
                    for label, spec in LABELS.items():
                        y = {k: spec[2] * v[spec[i]][:, t] for k, v in x.items()}
                        values[label] = y
                        for op in p.OPS:
                            target = y[op + ".swap"]
                            for b in ("clean", "natural"):
                                add(f"{op}.{label}.{b}", target - y[b])
                            add(
                                f"{op}.{label}.matched",
                                target - np.maximum(y[op + ".move"], y[op + ".rotate"]),
                            )
                            if op in ("foreign", "delta"):
                                add(
                                    f"{op}.{label}.against_same",
                                    target
                                    - np.maximum.reduce(
                                        [
                                            y["same." + s]
                                            for s in ("swap", "move", "rotate")
                                        ]
                                    ),
                                )
                                add(f"{op}.{label}.sign", target - y["negative"])
                    for op in ("foreign", "delta"):
                        own, donor = values["own"], values["donor"]
                        k = op + ".swap"
                        d = own[k] - own["clean"] - (donor[k] - donor["clean"])
                        add(op + ".prefer_own", d)
                        add(op + ".prefer_donor", -d)
    check(len(tests) == 1088, "comparison count")
    return tests


def verdict(gates, checks, tests):
    out = {}
    for fmt, roles in gates.items():
        eligible = all(a[k]["pass"] for a in roles for k in ("natural", "clean"))
        for t in (0, 1):
            roles_ok = []
            for role in range(2):
                a = checks[fmt][role][t]

                def passed(*names, fmt=fmt, t=t, role=role):
                    return all(
                        tests[f"{fmt}.{role}.{t}.{k}.{m}"]["pass"]
                        for k in names
                        for m in ("wins", "margin")
                    )

                def signal(op, dest, a=a, passed=passed):
                    return a[op]["pass"] and passed(
                        *(
                            f"{op}.{tag}.{b}"
                            for tag in ("loss", dest)
                            for b in ("clean", "natural", "matched")
                        )
                    )

                r = {"within": eligible and signal("within", "own")}
                for op in ("foreign", "delta"):
                    for dest in ("own", "donor"):
                        name = f"{op}.{dest}"
                        r[name] = (
                            r["within"]
                            and signal(op, dest)
                            and a["same"]["pass"]
                            and passed(name + ".against_same")
                            and (op != "delta" or passed(name + ".sign"))
                        )
                        r[name + ".dominant"] = r[name] and passed(
                            op + ".prefer_" + dest
                        )
                roles_ok.append(r)
            for k in roles_ok[0]:
                out[f"{fmt}.{t}.{k}"] = all(r[k] for r in roles_ok)
    return out


def paired(x):
    z = []
    for t in (0, 1):
        eligible = (x["clean"]["native"][:, t] * x["natural"]["native"][:, t]).astype(
            bool
        )
        rec = {"correct": int(eligible.sum())}
        for op in p.OPS:
            controls = (
                eligible
                & (x[op + ".move"]["native"][:, t] > 0)
                & (x[op + ".rotate"]["native"][:, t] > 0)
            )
            rec[op] = {
                k: np.flatnonzero(controls & (x[op + ".swap"][k][:, t] > 0)).tolist()
                for k in ("other", "donor", "same")
            }
        z.append(rec)
    return z


def grade(pairs, rows):
    data = {}
    checks = {}
    gate = {}
    stable = {}
    for j, fmt in enumerate(p.FORMATS):
        r = rows[96 * j : 96 * (j + 1)]
        checks[fmt] = audit(r)
        data[fmt] = [decode(pairs, r, role) for role in range(2)]
        gate[fmt] = [
            {k: order.pair.gate(x[k]) for k in ("natural", "clean")} for x in data[fmt]
        ]
        stable[fmt] = {
            "exact": sum(
                all(v[:4] == v[-4:] for v in row["scores"].values()) for row in r
            ),
            "same_winner": sum(
                sum(
                    (v["top"][i][0] if v["values"][i][0] > v["values"][i][1] else -1)
                    == (
                        v["top"][i - 4][0]
                        if v["values"][i - 4][0] > v["values"][i - 4][1]
                        else -1
                    )
                    for i in range(4)
                )
                for v in (row["scores"] for row in r)
            ),
        }
    tests = trio_stats.evaluate(terms(data), family=p.FAMILY)
    return {
        "tests": tests,
        "gate": gate,
        "layouts": stable,
        "audit": checks,
        "verdict": verdict(gate, checks, tests),
        "scores": {
            fmt: [order.pair.rr.summarize(x) for x in roles]
            for fmt, roles in data.items()
        },
        "paired": {fmt: [paired(x) for x in roles] for fmt, roles in data.items()},
    }


def main(root=p.ROOT):
    rows, hashes, layers = read(root)
    cohorts = {
        g: grade(pairs, rows[192 * i : 192 * (i + 1)])
        for i, (g, pairs) in enumerate(zip(p.GROUPS, p.panels(), strict=True))
    }
    replicated = {
        k: all(c["verdict"][k] for c in cohorts.values())
        for k in cohorts["320"]["verdict"]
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
