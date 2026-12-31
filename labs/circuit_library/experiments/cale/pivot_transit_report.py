"""Trace two consecutive cuts on the same stem, with matched alternatives."""

import json

import numpy as np

from experiments.cale import pivot_neighbor_report as paired
from experiments.cale import pivot_neighbor_verify as verify
from experiments.cale import pivot_transit as p
from experiments.cale.causal_stats import check

TOKENS = (
    "eddf1e047c94bbff21473bed04d4b54959fe4417667362769bd6ea9d1fa80d14",
    "2fc3dba4989ff75b275873481507a6a3cf5ea35bda9c819abb46e54a26373827",
    "a387c96ff703d79f6bedf485d64685db5c99b086de70e69893d4df4ba3ac1bda",
)


def validate(root, j):
    raw = (root / f"pivot-710/chain-{j}.json").read_bytes()
    x = json.loads(raw)
    prior = (root / f"pivot-706/prefix-{j}.json").read_bytes()
    ref = json.loads(prior)
    doc = json.loads((root / "pivot-neighbor-0-direct.json").read_bytes())
    check(
        verify.old.sha(prior) == doc["sources"]["hashes"][f"prefix-{j}.json"]
        and x["job"] == j
        and x["tokens"] == TOKENS[j]
        and x["spec"]
        == p.spec()
        == json.loads((root / "pivot-transit-inputs.json").read_bytes())
        and all(
            x[k] == ref[k]
            for k in ("prior", "weights", "projection", "source", "factors")
        )
        and len(x["fold"]) == x["undo_layers"] == x["permutation_layers"] == 40
        and len(x["rows"]) == 32,
        "anchors",
    )
    for i, (calls, full, samples, fallback) in enumerate(x["fold"]):
        expected = 32 * ([3] * 34 + [5, 13, 13, 13, 23, 33])[i]
        check(
            calls == expected
            and full == 1
            and samples == calls - 1
            and 0 <= fallback <= calls,
            "tiles",
        )
    for r, (k, n) in zip(x["rows"], p.ROWS, strict=True):
        expected = verify.labels(p.Panel(k), n, j)
        check(
            verify.old.valid(r["nativeHash"]) and r["ids"] == expected.tolist(),
            "native row",
        )
        verify.scores(np.asarray(r["scores"]), expected, p.ARMS)
    return x, verify.old.sha(raw)


def arrange(jobs):
    values = np.array([[r["scores"] for r in x["rows"]] for x in jobs])
    check(values.shape == (3, 32, len(p.ARMS), 64, 9), "raw layout")
    # job, context, block, panel, wording, cue, arm, stem group, order, score
    return (
        values.reshape(3, 2, 2, 2, 2, 2, len(p.ARMS), 32, 2, 9)
        .transpose(1, 6, 2, 7, 0, 3, 5, 8, 4, 9)
        .reshape(2, len(p.ARMS), 192, 2, 2, 2, 2, 9)
    )


def tests(e):
    l = e["late"]
    a = e["early0.only"]
    b = e["early0.38.only"]
    c = e["early0.38.closed"]
    return dict(
        zip(
            p.TESTS,
            (
                l,
                2 * a - l,
                l - 2 * e["early0.closed"],
                a - e["early0.closed"],
                2 * e["late.38.only"] - l,
                l - 2 * e["late.38.closed"],
                2 * b - a,
                a - 2 * c,
                b - c,
                b - e["early0.37.only"],
                b - e["early1.38.only"],
                b - e["final0.38.only"],
                a - e["final0.only"],
                2 * b - l,
                l - e["markers"],
            ),
            strict=True,
        )
    )


def summaries(y, draws):
    native = y[0]
    # Same block/quarter requirements as 706. Only unequal panels were run.
    margin = native[..., 0] - np.where(
        native[..., 0] == native[..., 5], native[..., 6], native[..., 5]
    )
    check((paired.wins(native) == (margin > 0)).all(), "strict")
    q = margin.reshape(2, 4, 24, 2, 2, 2, 2)
    good = (q > 0).sum(2)
    ok = (good.sum(1) >= 80) & (good.min(1) >= 17) & (q.mean(2).min(1) > 0)
    eligible = bool(ok.all())
    decision = {}
    keys = {}
    for k, a in zip(p.ARMS, y, strict=True):
        keys[k], decision[k] = paired.outcomes(native, a)
    for k, flips in keys.items():
        decision[k]["shared"] = int((flips & keys["late"]).sum())
        if k.endswith(".only"):
            decision[k]["both"] = int(
                (flips & keys["late"] & ~keys[k[:-4] + "closed"]).sum()
            )
    result = {
        "eligible": eligible,
        "bad": np.argwhere(~ok).tolist(),
        "quarterWins": good.tolist(),
        "quarterMeans": q.mean(2).tolist(),
        "decisions": decision,
    }
    for name, col in paired.METRICS.items():
        raw = {}
        values = {}
        for label, arm in zip(p.ARMS, y, strict=True):
            power, value, details = paired.gaps(native, arm, col)
            raw[label] = value
            values[label] = dict(details, **paired.ratio(value, power, draws))
        signs = {k: paired.sign(v) for k, v in tests(raw).items()}
        passed = [v["pass"] for v in signs.values()]
        result[name] = {
            "values": values,
            "tests": signs,
            "serial": eligible and all(passed[:13]),
            "dominant": eligible and all(passed),
        }
    return result


def diagnostics(y):
    # Keep all asymmetric pairs and all coincident failures for local inspection.
    out = []
    for s, b, q, z in np.ndindex(192, 2, 2, 2):
        a = y[:, s, b, q, z]
        flags = paired.wins(a)
        if flags[0].all():
            continue
        word = p.prev.prev.prev.prev.variants(p.stems()[s])[2 * b][z]
        out.append(
            {
                "indices": [s, b, q, z],
                "letters": word,
                "target": word[q * 5],
                "wins": flags.tolist(),
                "winners": a[..., 3].astype(int).tolist(),
                "ties": (a[..., 5] == a[..., 6]).tolist(),
                "near": (a[..., 0] - a[..., 1]).tolist(),
                "far": (a[..., 0] - a[..., 2]).tolist(),
            }
        )
    return out


def run(root):
    jobs, hashes = zip(*(validate(root, j) for j in range(3)), strict=True)
    check(
        all(
            x["weights"] == jobs[0]["weights"] and x["factors"] == jobs[0]["factors"]
            for x in jobs
        ),
        "common model",
    )
    check(p.FAMILY == paired.p.FAMILY and 4 * len(p.TESTS) < p.FAMILY, "test family")
    draws = paired.old.draws(p)
    contexts = []
    for y in arrange(jobs):
        a = summaries(y, draws)
        a["cases"] = diagnostics(y)
        check(
            len(a["cases"]) == 1536 - a["decisions"]["native"]["both"], "all failures"
        )
        contexts.append(a)
    result = {
        key: all(c[m][key] for c in contexts for m in paired.METRICS)
        for key in ("serial", "dominant")
    }
    return {
        "verdict": result,
        "sources": list(hashes),
        "spec": p.spec(),
        "tokens": list(TOKENS),
        "arms": list(p.ARMS),
        "contexts": contexts,
    }


if __name__ == "__main__":
    out = run(p.ROOT)
    paired.write(p.ROOT / "pivot-transit.json", out)
    print(out["verdict"])
    for c in out["contexts"]:
        print(
            c["eligible"],
            c["decisions"]["late"]["reverse"],
            [
                [k for k, v in c[m]["tests"].items() if not v["pass"]]
                for m in paired.METRICS
            ],
        )
