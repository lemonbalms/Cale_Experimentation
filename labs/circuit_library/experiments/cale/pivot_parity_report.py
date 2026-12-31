"""Test whether the naturally decodable interaction changes the same final answers."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_concord_report as previous
from experiments.cale import pivot_parity as p
from experiments.cale import pivot_parity_verify as verify
from experiments.cale.causal_stats import check

core = previous.core
GATES = ("basic", "matched", "donor", "readout", "path", "strong")
REPAIRS = {"cue": "query", "order": "layout", "cut": "borrow", "flip": "borrow"}


def direct(s, targets, rivals):
    a, b = s[:, 0], s[:, 1]
    rows = np.arange(96)
    answer = a[rows, targets]
    top = b[rows, targets]
    bottom = b[rows, rivals]
    hit = (a >= answer[:, None]).sum(1) == 1
    first = (b >= top[:, None]).sum(1) == 1
    last = (b <= bottom[:, None]).sum(1) == 1
    return {
        "native": int(hit.sum()),
        "best": int(first.sum()),
        "worst": int(last.sum()),
        "pair": int((first & last).sum()),
    }, top - bottom


def count_repair(y, e):
    good = core.old.metrics(y["native"])[:, 3] > 0
    changed = core.old.metrics(y[e])[:, 3] > 0
    back = core.old.metrics(y[REPAIRS[e]])[:, 3] > 0
    return {
        "lost": int((good & ~changed).sum()),
        "back": int((good & ~changed & back).sum()),
        "newLoss": int((good & changed & ~back).sum()),
    }


def effects(f, signal):
    x = f["native"]
    cut = x - f["cut"]
    flip = x - f["flip"]
    read = x - f["readFlip"]
    put = f["add"] - f["base"]
    return {
        "remove": cut,
        "write": put,
        "flip": flip,
        "baseFlip": f["add"] - f["negative"],
        "cueDamage": x - f["cue"],
        "orderDamage": x - f["order"],
        "cueRepair": f["query"] - f["cue"],
        "orderRepair": f["layout"] - f["order"],
        "aboveSame": f["same"] - np.maximum(f["cue"], f["order"]),
        **{k: f[k] - f["flip"] for k in p.MATCH},
        "borrow": f["borrow"] - f["cut"],
        "reversal": f["borrow"] - f["reverse"],
        "conservation": f["borrow"] - x,
        "readRemove": x - f["readCut"],
        "readFlip": read,
        "readOverRest": f["restFlip"] - f["readFlip"],
        "readHalf": read - flip / 2,
        "writeAboveHalf": put - cut / 2,
        "agreement": ((cut * signal) > 0).astype(float) - 0.5,
    }


def compare(groups):
    a, b, d = [groups[k] for k in p.GROUPS]
    return dict(
        zip(
            p.FURTHER,
            (
                v
                for key in ("flip", "remove")
                for v in (d[key] - a[key], d[key] - b[key], d[key] - a[key] - b[key])
            ),
            strict=True,
        )
    )


def verdict(ok, all_four):
    basic = all(ok[k] for k in p.TESTS[:9])
    matched = all(ok[k] for k in p.MATCH)
    donor = ok["borrow"] and ok["reversal"]
    readout = all(ok[k] for k in ("readRemove", "readFlip", "readOverRest", "readHalf"))
    path = basic and matched and donor and readout
    strong = path and all_four and ok["agreement"] and ok["writeAboveHalf"]
    return {
        "basic": basic,
        "matched": matched,
        "donor": donor,
        "readout": readout,
        "path": path,
        "strong": strong,
    }


def evaluate(y, signal, matched, ready, all_four):
    f = {k: v[:, 0] - v[:, 1] for k, v in y.items()}
    d = effects(f, signal)
    check(tuple(d) == p.TESTS, "registered effects")
    tests = core.signed_tests(d, ready, p.TESTS, p.FAMILY)
    for k in p.MATCH:
        if not matched[k]["valid"]:
            for side in tests[k].values():
                side["passed"] = False
    ok = {k: v["positive"]["passed"] for k, v in tests.items()}
    rec = {k: count_repair(y, k) for k in REPAIRS}
    events = {k: core.old.transitions(y["native"], v) for k, v in y.items()}
    for k, v in rec.items():
        check(
            v["lost"] - v["back"] + v["newLoss"] == events[REPAIRS[k]]["lost"],
            "same answers",
        )
    detail = {
        "events": events,
        "repairs": rec,
        "tests": tests,
        "gates": verdict(ok, all_four),
    }
    return detail, d, f


def cell(jobs, i, z):
    b, c, w, q = p.indices(i)
    eligible = all(core.baseline(jobs, j, z)["ok"] for j in (i, i ^ 1))
    quartet = eligible and all(core.baseline(jobs, j, 1 - z)["ok"] for j in (i, i ^ 1))
    row = {
        "row": i,
        "block": b + 1,
        "word": p.LABELS[w],
        "context": c,
        "placement": z,
        "cue": ("first", "last")[q],
        "eligible": eligible,
        "quartet": quartet,
        "direct": {},
        "dose": {},
    }
    ids = np.array([ord(pair[z][5 * q]) - 65 for pair in p.words(i)])
    rivals = np.array([ord(pair[z]) - 65 for pair in p.rival(i)])
    offsets = {}
    for h in p.GROUPS:
        y = np.stack([job[i]["signals"][h] for job in jobs])
        local = y[:, z::2].transpose(1, 0, 2, 3).reshape(96, 2, 26)
        row["direct"][h], offsets[h] = direct(local, ids, rivals)
        row["dose"][h] = {
            k: previous.matching(
                np.stack([job[i]["dose"][h][k] for job in jobs])[:, z::2]
            )
            for k in p.MATCH
        }
    data = {}
    for stage in p.READS:
        scores = {
            k: core.interleave([job[i][stage][k] for job in jobs], z) for k in p.NAMES
        }
        out = {}
        series = {}
        groups = {}
        for h in p.GROUPS:
            y = {
                "native": scores["native"],
                **{k: scores[h + "." + k] for k in (*p.EDIT, *p.MATCH)},
            }
            out[h], groups[h], gaps = evaluate(
                y, offsets[h], row["dose"][h], eligible, quartet
            )
            series.update({h + ".gap." + k: v for k, v in gaps.items()})
            series.update({h + "." + k: v for k, v in groups[h].items()})
            series[h + ".signal"] = offsets[h]
        added = compare(groups)
        out["compare"] = core.signed_tests(added, eligible, p.FURTHER, p.FAMILY)
        series.update(added)
        out["means"] = {k: float(v.mean()) for k, v in series.items()}
        row[stage] = out
        data[stage] = series
    return row, data


def summarize(cells, weights):
    rows = [r for r, _ in cells]
    check([r["block"] for r in rows] == [1] * 8 + [2] * 8, "panel")
    report = {
        "eligible": sum(r["eligible"] for r in rows),
        "quartet": sum(r["quartet"] for r in rows),
        "dose": {},
        "direct": {},
    }
    for h in p.GROUPS:
        report["direct"][h] = core.add_fields([r["direct"][h] for r in rows])
        # Crossed placement and question signs duplicate the same D across 4 prompts.
        report["direct"][h]["firstPair"] = sum(
            r["direct"][h]["pair"]
            for r in rows
            if r["placement"] == 0 and r["cue"] == "first"
        )
        if rows[0]["context"] != 1:
            check(
                report["direct"][h]["firstPair"] * 4 == report["direct"][h]["pair"],
                "reversed pair",
            )
        report["dose"][h] = {}
        for k in p.MATCH:
            ds = [r["dose"][h][k] for r in rows]
            report["dose"][h][k] = {
                "min": min(x["min"] for x in ds),
                "max": max(x["max"] for x in ds),
                **{v: sum(x[v] for x in ds) for v in ("failed", "total", "missing")},
            }
    for stage in p.READS:
        series = list(cells[0][1][stage])
        a = np.stack(
            [np.stack([data[stage][k] for k in series], axis=1) for r, data in cells]
        )
        matrix = a.reshape(2, 8, 96, -1).mean(axis=1).reshape(192, -1)
        ci = dict(
            zip(
                series,
                previous.prior.last.paired_interval(weights, matrix).tolist(),
                strict=True,
            )
        )
        panel = {"ci": ci}
        for h in p.GROUPS:
            items = [r[stage][h] for r in rows]
            panel[h] = {
                "gates": {k: sum(x["gates"][k] for x in items) for k in GATES},
                "counts": {
                    t: [
                        sum(x["tests"][t][side]["passed"] for x in items)
                        for side in ("positive", "negative")
                    ]
                    for t in p.TESTS
                },
                "events": {
                    k: core.add_fields([x["events"][k] for x in items])
                    for k in items[0]["events"]
                },
                "repairs": {
                    k: core.add_fields([x["repairs"][k] for x in items])
                    for k in REPAIRS
                },
            }
        panel["compare"] = {
            k: [
                sum(r[stage]["compare"][k][side]["passed"] for r in rows)
                for side in ("positive", "negative")
            ]
            for k in p.FURTHER
        }
        panel["dominant"] = sum(
            all(
                r[stage]["compare"][k]["positive"]["passed"]
                for k in ("jointOver7", "jointOver6", "lossOver7", "lossOver6")
            )
            for r in rows
        )
        report[stage] = panel
    return report


def run(root=p.ROOT):
    jobs, doc = verify.load(root)
    cells = [cell(jobs, i, z) for i in range(p.CELLS) for z in (0, 1)]
    rows = [x[0] for x in cells]
    count = sum(
        sum(len(v) for v in r[s]["compare"].values())
        + sum(len(v) for h in p.GROUPS for v in r[s][h]["tests"].values())
        for r in rows
        for s in p.READS
    )
    check(count == p.TAILS, "test family")
    weights = core.draws(p)
    summary = [
        summarize([cell for cell in cells if cell[0]["context"] == c], weights)
        for c in range(3)
    ]
    confirmed = {
        h: {
            k: all(summary[c]["live"][h]["gates"][k] == 16 for c in (0, 2))
            for k in GATES
        }
        for h in p.GROUPS
    }
    doc.update(summary=summary, rows=rows, confirmed=confirmed, tails=count)
    return doc


if __name__ == "__main__":
    doc = core.old.stable(run())
    full.atomic(
        p.ROOT / "pivot-parity.json",
        json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
    )
    print(doc["confirmed"])
    for s in doc["summary"]:
        print(s["direct"]["seven"], s["live"]["seven"]["gates"])
