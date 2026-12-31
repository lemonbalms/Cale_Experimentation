"""Condition-level reversal, exact positional contrasts and paired restoration results."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_chicory_report as old
from experiments.cale import pivot_strait as p
from experiments.cale import pivot_strait_verify as verify
from experiments.cale.causal_stats import check

interleave = old.prev.prior.interleave
CORNERS = {v: i for i, v in enumerate(p.CORNERS)}
SIGNS = (("positive", 1), ("negative", -1))


def interaction(f, k, v, gate=0, index=CORNERS):
    def q_cost(vs):
        return f[index[0, gate, k, vs]] - f[index[1, gate, k, vs]]

    return q_cost(v) - q_cost("none")


def positions(mode, site):
    return ("all" if mode == "value" else site, "all" if mode == "key" else site)


def regions(mode, design=p):
    if mode != "both":
        return design.REGIONS
    return tuple(s for s in design.REGIONS if (s, s) in design.PAIRS)


def measure(f, design=p):
    p = design
    index = {corner: i for i, corner in enumerate(p.CORNERS)}
    check(f.shape == (len(p.CORNERS), 96) and np.isfinite(f).all(), "paired grid")
    out = {}
    for g, key, flip in [(0, "whole", "flip"), (1, "gate", "gateFlip")]:
        a, b = [interaction(f, k, "all", g, index) for k in p.BINARY]
        out[key + "Before"], out[key + "After"] = a, b
        out[key] = b - a
        out[flip] = ((a < 0) & (b > 0)).astype(float) - 0.5

    def joint(k, v):
        return interaction(f, k, v, index=index) - interaction(
            f, "none", v, index=index
        )

    for mode in p.MODES:
        for s in regions(mode, p):
            out[f"{mode}.put.{s}"] = joint(*positions(mode, s))
            out[f"{mode}.back.{s}"] = out["whole"] - joint(*positions(mode, "no_" + s))
    for k in p.GROUPS:
        for v in p.GROUPS:
            out[f"map.{k}.{v}"] = joint(k, v)
    return out


def with_comparisons(d, peer):
    result = dict(d)
    result["peer"] = d["whole"] - peer["whole"]
    result["peerGate"] = d["gate"] - peer["gate"]
    for mode in p.MODES:
        for effect in ("put", "back"):
            key = f"{mode}.{effect}"
            main = d[key + ".ends"]
            result[key + "Excess.peer"] = main - peer[key + ".ends"]
            if mode != "both":
                for ref in p.MATCHED:
                    result[key + "Excess." + ref] = main - d[key + "." + ref]
    return result


def reversal_verdict(tests, means):
    def yes(name):
        return tests[name]["positive"]["passed"]

    def reversal(name):
        return means[name + "Before"] < 0 < means[name + "After"] and yes(name)

    passed = reversal("whole") and reversal("gate")
    d = {
        "originalGate": reversal("whole"),
        "oppositeGate": reversal("gate"),
        "reversal": passed,
        "items": passed and yes("flip") and yes("gateFlip"),
        "exceedsSibling": passed and yes("peer") and yes("peerGate"),
    }
    return d


def decisions(tests, means):
    d = reversal_verdict(tests, means)
    passed = d["reversal"]

    def yes(name):
        return tests[name]["positive"]["passed"]

    for mode in p.MODES:
        for s in regions(mode):
            d[mode + "." + s] = passed and all(
                yes(mode + "." + kind + "." + s) for kind in ("put", "back")
            )
        refs = () if mode == "both" else p.MATCHED
        d[mode + ".matched"] = d[mode + ".ends"] and all(
            yes(f"{mode}.{kind}Excess.{ref}")
            for kind in ("put", "back")
            for ref in refs
        )
        d[mode + ".sibling"] = d[mode + ".matched"] and all(
            yes(f"{mode}.{kind}Excess.peer") for kind in ("put", "back")
        )
    return d


def signed_tests(d, ready, keys, family):
    check(set(d) >= set(keys), "comparisons")
    tests = {}
    for k in keys:
        tests[k] = {}
        for side, sign in SIGNS:
            e = old.prev.evidence(sign * d[k])
            e["passed"] = bool(
                ready
                and e["p"] < 0.025 / family
                and min(e["quarters"]) > 0
                and e["mean"] > 0
            )
            tests[k][side] = e
    return tests


def analyze(d, ready, *, design=p, judge=decisions):
    p = design
    tests = signed_tests(d, ready, p.COMPARE, p.FAMILY)
    means = {k: float(v.mean()) for k, v in d.items()}
    flips = {k: int((d[k] > 0).sum()) for k in ("flip", "gateFlip")}
    return {
        "means": means,
        "tests": tests,
        "flips": flips,
        "verdict": judge(tests, means),
    }


def recover(y, h, design=p):
    p = design

    def correct(key):
        return old.metrics(y[key])[:, 3] > 0

    native = correct("native")
    full_swap = correct(p.arm(h, 1, 0, "all", "all"))
    lost = native & ~full_swap
    pairs = {}
    for mode in p.MODES:
        for s in regions(mode, p):
            k = p.arm(h, 1, 0, *positions(mode, "no_" + s))
            restored = correct(k)
            before = correct(p.arm(h, 1, 0, *positions(mode, s)))
            pairs[mode + "." + s] = {
                "lost": int(lost.sum()),
                "back": int((lost & restored).sum()),
                "newLoss": int((native & full_swap & ~restored).sum()),
                "both": int((lost & restored & ~before).sum()),
            }
            check(
                int((native & ~restored).sum())
                == pairs[mode + "." + s]["lost"]
                - pairs[mode + "." + s]["back"]
                + pairs[mode + "." + s]["newLoss"],
                "restored items",
            )
    return pairs


def baseline(jobs, i, z):
    y = interleave([j[i]["live"]["native"] for j in jobs], z)
    metrics = old.metrics(y)
    m = metrics[:, 2].reshape(4, 24)
    return {
        "ok": old.prev.prior.eligible(metrics),
        "quarters": (m > 0).sum(1).tolist(),
        "margin": m.mean(1).tolist(),
    }


def cell(jobs, i, z, *, design=p, contrasts=with_comparisons, judge=decisions):
    p = design
    b, c, w, q = p.indices(i)
    ref = baseline(jobs, i, z)
    ready = ref["ok"] and baseline(jobs, i ^ 1, z)["ok"]
    row = {
        "row": i,
        "placement": z,
        "block": b + 1,
        "context": c,
        "code": p.CODES[c][z],
        "word": p.LABELS[w],
        "cue": ("first", "last")[q],
        "original": ref,
        "eligible": ready,
    }
    data = {}
    for stage in p.STAGES:
        local = stage in ("pre", "post")
        slot = {}
        if not local:
            y = {k: interleave([j[i][stage][k] for j in jobs], z) for k in p.NAMES}
            slot["events"] = {k: old.transitions(y["native"], v) for k, v in y.items()}
        effects = {}
        for h in p.HEADS:
            if local:
                arrays = np.asarray(
                    [j[i]["local"][str(h)][p.STAGES.index(stage)] for j in jobs]
                )
                grid = arrays[:, :, z::2].transpose(1, 2, 0).reshape(len(p.CORNERS), 96)
            else:
                a = np.array([y[p.arm(h, *args)] for args in p.CORNERS])
                grid = a[:, :, 0] - a[:, :, 1]
            effects[h] = measure(grid, p)
        for h, sibling in zip(p.HEADS, reversed(p.HEADS), strict=True):
            key = str(h)
            d = contrasts(effects[h], effects[sibling])
            slot[key] = analyze(d, ready, design=p, judge=judge)
            if not local:
                slot[key]["recovery"] = recover(y, h, p)
            data[stage, key] = d
        row[stage] = slot
    return row, data


def add_fields(records):
    return {k: sum(t[k] for t in records) for k in records[0]}


def combine(records, design=p):
    p = design
    counts = {
        key: {
            side: sum(r["tests"][key][side]["passed"] for r in records)
            for side, _ in SIGNS
        }
        for key in p.COMPARE
    }
    out = {
        "counts": counts,
        **{k: add_fields([r[k] for r in records]) for k in ("flips", "verdict")},
    }
    if "recovery" in records[0]:
        out["recovery"] = {
            k: add_fields([r["recovery"][k] for r in records])
            for k in records[0]["recovery"]
        }
    return out


def summarize(panel, weights, design=p, *, interval=old.interval):
    p = design
    rows = [r for r, _ in panel]
    check([r["block"] for r in rows] == [1] * 8 + [2] * 8, "cohorts")
    out = {"eligible": sum(r["eligible"] for r in rows)}
    for stage in p.STAGES:
        out[stage] = {}
        if stage in p.READS:
            out[stage]["events"] = {
                k: add_fields([r[stage]["events"][k] for r in rows]) for k in p.NAMES
            }
        for h in ("7", "6"):
            stats = combine([r[stage][h] for r in rows], p)
            d = [v[stage, h] for _, v in panel]
            names = list(d[0])
            # All 8 variants of a stem in a block share the same bootstrap index.
            values = np.array([[x[k] for k in names] for x in d])
            matrix = (
                values.reshape(2, 8, len(names), 96)
                .mean(1)
                .transpose(0, 2, 1)
                .reshape(192, len(names))
            )
            stats["ci"] = dict(
                zip(names, interval(weights, matrix).tolist(), strict=True)
            )
            out[stage][h] = stats
    return out


def run(root=p.ROOT):
    jobs, doc = verify.load(root)
    cells = [cell(jobs, i, z) for i in range(p.CELLS) for z in (0, 1)]
    return assemble(doc, cells, p)


def draws(p):
    rng = np.random.default_rng(p.SEED)
    return (
        np.hstack(
            [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(2)]
        )
        / 192
    )


def assemble(doc, cells, design, *, interval=old.interval):
    p = design
    doc["rows"] = [r for r, _ in cells]
    weights = draws(p)
    doc["summary"] = [
        summarize(
            [v for v in cells if v[0]["context"] == c], weights, p, interval=interval
        )
        for c in range(3)
    ]
    count = sum(
        len(t)
        for r in doc["rows"]
        for stage in p.STAGES
        for h in ("7", "6")
        for t in r[stage][h]["tests"].values()
    )
    check(count == p.TAILS, "family")
    return doc


if __name__ == "__main__":
    doc = old.stable(run())
    full.atomic(
        p.ROOT / "pivot-strait.json",
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n",
    )
    for i, s in enumerate(doc["summary"]):
        print(i, s["eligible"], s["live"]["7"]["verdict"])
