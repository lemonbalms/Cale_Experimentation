"""Judge actual conditional effects after the weight edit and exact restoration."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_alphabet as p
from experiments.cale import pivot_alphabet_verify as verify
from experiments.cale import pivot_littoral_report as last
from experiments.cale.causal_stats import check

core = last.core


def effects(y, e):
    def grid(q, k, v):
        return y[p.arm(e, q, k, v)]

    def step(k, v):
        return (
            grid(0, k, v)[:, 0]
            - grid(0, k, v)[:, 1]
            - (grid(1, k, v)[:, 0] - grid(1, k, v)[:, 1])
        )

    def j(v):
        return (step("all", v) - step("all", "none")) - (
            step("none", v) - step("none", "none")
        )

    m = core.old.metrics(grid(0, "none", "none"))
    whole = j("all")
    return {
        "put": j("late"),
        "back": whole - j("no_late"),
        "whole": whole,
        "gap": m[:, 1],
        "margin": m[:, 2],
    }


def contrasts(d):
    orig, cut, kept = (d[k] for k in ("restore", "cut", "only"))
    return {
        "positive": orig,
        "loss": orig - cut,
        "halfLost": orig * 0.5 - cut,
        "retained": kept,
        "halfRetained": kept - orig * 0.5,
        **{k: d[k] - cut for k in p.CONTROLS},
    }


def judge(d, ready):
    tests = core.signed_tests(contrasts(d), ready, p.TESTS, p.FAMILY)
    passed = {k: v["positive"]["passed"] for k, v in tests.items()}
    return {
        "tests": tests,
        "confirmed": all(passed.values()),
        "majority": all(passed[k] for k in p.TESTS[:5]),
        "againstControls": all(passed[k] for k in p.CONTROLS),
    }


def measure(y, ready):
    raw = {edit: effects(y, edit) for edit in p.STATES}
    series = {}
    decisions = {}
    for k in p.EFFECTS:
        d = {name: item[k] for name, item in raw.items()}
        decisions[k] = judge(d, ready)
        for code, v in (("value", d), ("contrast", contrasts(d))):
            for key, x in v.items():
                series[f"{k}.{code}.{key}"] = x
    events = {}
    for edit in p.STATES:
        native = y[p.arm(edit, 0, "none", "none")]
        swap = y[p.arm(edit, 1, "all", "all")]
        undo = y[p.arm(edit, 1, "all", "no_late")]
        base, other, restored = [
            core.old.metrics(x)[:, 3] > 0 for x in (native, swap, undo)
        ]
        events[edit] = {
            "native": core.old.transitions(y["native"], native),
            "swap": core.old.transitions(native, swap),
            "recovered": int((base & ~other & restored).sum()),
            "newLoss": int((base & other & ~restored).sum()),
        }
    return {
        "judgments": decisions,
        "events": events,
        "means": {k: float(x.mean()) for k, x in series.items()},
    }, series


def cell(jobs, i, z):
    valid = core.baseline(jobs, i, z)["ok"] and core.baseline(jobs, i ^ 1, z)["ok"]
    b, c, w, q = p.source.indices(i)
    row = {
        "row": i,
        "placement": z,
        "block": b + 1,
        "context": c,
        "eligible": valid,
        "word": p.source.LABELS[w],
        "cue": ("first", "last")[q],
        "dose": {
            e: float(np.mean([a[i]["perturb"][e][z::2] for a in jobs]))
            for e in p.STATES
        },
    }
    data = {}
    for stage in p.READS:
        y = {k: core.interleave([job[i][stage][k] for job in jobs], z) for k in p.NAMES}
        row[stage], data[stage] = measure(y, valid)
    return row, data


def summarize(cells, weights):
    rows = [r for r, _ in cells]
    check([r["block"] for r in rows] == [1] * 8 + [2] * 8, "order")
    panel = {
        "eligible": sum(r["eligible"] for r in rows),
        "dose": {e: float(np.mean([r["dose"][e] for r in rows])) for e in p.STATES},
    }
    for stage in p.READS:
        labels = list(cells[0][1][stage])
        arr = np.stack(
            [np.stack([a[stage][k] for k in labels], axis=1) for _, a in cells]
        )
        matrix = arr.reshape(2, 8, 96, -1).mean(1).reshape(192, -1)
        ci = dict(
            zip(labels, last.paired_interval(weights, matrix).tolist(), strict=True)
        )
        details = [x[stage] for x in rows]
        decisions = {}
        for k in p.EFFECTS:
            stats = [x["judgments"][k] for x in details]
            decisions[k] = {
                u: sum(x[u] for x in stats)
                for u in ("confirmed", "majority", "againstControls")
            }
            decisions[k]["passes"] = {
                t: sum(x["tests"][t]["positive"]["passed"] for x in stats)
                for t in p.TESTS
            }
        events = {}
        for e in p.STATES:
            batch = [x["events"][e] for x in details]
            events[e] = {
                k: core.add_fields([a[k] for a in batch]) for k in ("native", "swap")
            }
            events[e].update(
                {k: sum(a[k] for a in batch) for k in ("recovered", "newLoss")}
            )
        panel[stage] = {
            "ci": ci,
            "decisions": decisions,
            "events": events,
            "joint": sum(
                all(r["judgments"][k]["confirmed"] for k in ("put", "back"))
                for r in details
            ),
        }
    return panel


def run(root=p.ROOT):
    jobs, doc = verify.load(root)
    cells = [cell(jobs, i, z) for i in range(p.CELLS) for z in (0, 1)]
    rows = [r for r, _ in cells]
    count = sum(
        len(s)
        for r in rows
        for stage in p.READS
        for item in r[stage]["judgments"].values()
        for s in item["tests"].values()
    )
    check(count == p.TAILS, "family")
    weights = core.draws(p)
    summary = [
        summarize([x for x in cells if x[0]["context"] == c], weights) for c in range(3)
    ]
    parent = json.loads((root / "pivot-newline.json").read_bytes())
    check(
        parent["hashes"] == doc["parent"] and parent["spec"] == p.spec(),
        "parent scores",
    )
    for row, prev in zip(rows, parent["rows"], strict=True):
        check(
            all(
                row[k] == prev[k]
                for k in (
                    "row",
                    "placement",
                    "block",
                    "context",
                    "word",
                    "cue",
                    "eligible",
                )
            ),
            "same cell",
        )
        for stage in p.READS:
            for k, prior in (
                ("put", "value.put.late"),
                ("back", "value.back.late"),
                ("whole", "whole"),
            ):
                check(
                    abs(
                        row[stage]["means"][k + ".value.restore"]
                        - prev[stage]["7"]["means"][prior]
                    )
                    < 1e-8,
                    "identical restored effect",
                )
    parent_pass = [
        s["live"]["7"]["verdict"]["value.confirmed"] for s in parent["summary"]
    ]
    doc.update(
        rows=rows,
        summary=summary,
        tails=count,
        parentPass=parent_pass,
        supported=all(
            summary[c]["live"]["joint"] == parent_pass[c] == 16 for c in (0, 2)
        ),
    )
    return doc


if __name__ == "__main__":
    doc = core.old.stable(run())
    full.atomic(
        p.ROOT / "pivot-alphabet.json",
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n",
    )
    print(
        "parent",
        doc["parentPass"],
        "joint",
        [s["live"]["joint"] for s in doc["summary"]],
        doc["supported"],
    )
