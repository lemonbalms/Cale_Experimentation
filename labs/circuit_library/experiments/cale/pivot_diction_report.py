"""Score a reciprocal wording change while the recipient residual remains fixed."""

import json
from itertools import product
from math import comb

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_diction as p
from experiments.cale import pivot_diction_verify as verify
from experiments.cale import pivot_littoral_report as intervals
from experiments.cale import pivot_strait_report as core
from experiments.cale.causal_stats import check

INDEX = verify.INDEX
N = len(p.NAMES)
C = len(p.CUBE)
M = len(p.MASKS)
K = len(p.OPTIONS)
SWAP = INDEX[p.arm("home", "opposite")]
BACK = {s: INDEX["back." + s] for s in p.RESTORE}
CONTROLLED = ("late", "keyLate", "valueLate")
CONTROLS = ("early", "markers", "word")


def expand(gaps):
    """Contrast two cue switches, cancelling terms not involving a value edit."""
    scores = gaps[: M * K].reshape(M, K, -1)
    lead = sum(
        (-1) ** (q + k + int(t == 58)) * scores[:, i + 2]
        for i, (q, k, t) in enumerate(p.TERMS)
    )
    return {"lead": lead, "damage": scores[:, 0] - scores[:, 1]}


def shapley(f):
    parts = {}
    for bit, factor in enumerate(p.FACTORS):
        terms = [
            (f[i] - f[i | (1 << bit)]) * (3 // comb(3, i.bit_count()))
            for i in range(C)
            if not (i >> bit) & 1
        ]
        parts["phi." + factor] = sum(terms) / 12
    check(
        np.allclose(sum(parts.values()), f[0] - f[15], rtol=0, atol=1e-9), "factor sum"
    )
    return parts


def contrasts(pair):
    a, b = pair
    check(a.shape == b.shape == (M, 96), "paired stems")
    f = a - b
    shift = f[0] - f[15]
    r = {
        "positive": a[0],
        "negative": -b[0],
        "home": f[0],
        "away": -f[15],
        "shift": shift,
    }
    for j, m in enumerate(p.MASKS):
        if m in ("home", p.FULL):
            continue
        ret = f[p.MASKS.index(p.complement(m))]
        put = f[0] - f[j]
        back = ret - f[15]
        for k, x in zip(
            p.MEASURES,
            (put, back, put - shift / 2, back - shift / 2, -f[j], ret),
            strict=True,
        ):
            r[m + "." + k] = x
    for m, way, s in product(CONTROLLED, ("put", "back"), CONTROLS):
        r[m + "." + way + "." + s] = r[m + "." + way] - r[s + "." + way]
    r.update(shapley(f))
    check(tuple(r) == p.KEYS, "ordered effects")
    return r


def assess(d, valid):
    tests = core.signed_tests(d, valid, p.KEYS, p.FAMILY)

    def pos(k):
        return tests[k]["positive"]["passed"]

    original = (
        pos("home")
        and tests["positive"]["positive"]["mean"] > 0
        and tests["negative"]["positive"]["mean"] > 0
    )
    full = original and pos("away") and pos("shift")
    gates = {"original": bool(original), "full": bool(full)}
    for m in p.MASKS:
        if m in ("home", p.FULL):
            continue
        gates[m] = bool(full and all(pos(m + "." + s) for s in p.MEASURES))
        if m in CONTROLLED:
            gates[m + ".specific"] = gates[m] and all(
                pos(m + "." + w + "." + s)
                for w, s in product(("put", "back"), CONTROLS)
            )
    return {"tests": tests, "gates": gates}


def join(jobs, i, z, fn):
    grid = np.stack([fn(job[i]) for job in jobs], axis=2)
    check(grid.shape[:3] == (N, 64, 3), "job ordering")
    return grid[:, z::2].reshape(N, 96, *grid.shape[3:])


def unique(y):
    return (y[..., 0] == y[..., 4]) & (y[..., 4] > y[..., 5])


def events(y, r, tied):
    """Original runner stays fixed, even if a different token overtakes it."""
    good = unique(y)
    a = good[0]
    lost = a & ~good[SWAP]
    fixed = y[:, :, 0] - r
    close = y[0, :, 4] - y[0, :, 5] <= 1
    swap = y[SWAP]
    tie = swap[:, 4] == swap[:, 5]
    original = y[0, :, 3]
    rival = swap[:, 1] == swap[:, 4]
    result = {
        "wins": a,
        "tiedSecond": a & tied,
        "lost": lost,
        "gain": ~a & good[SWAP],
        "near": a & close,
        "nearLost": lost & close,
        "tie": lost & tie,
        "runnerWins": lost & ~tie & (swap[:, 2] == original),
        "endpointWins": lost & ~tie & rival,
        "stillAhead": lost & (swap[:, 0] > swap[:, 1]),
        "beatsRunner": lost & (fixed[SWAP] > 0),
        "tiedSecondLost": lost & tied,
        "bothAhead": lost & (fixed[SWAP] > 0) & (swap[:, 0] > swap[:, 1]),
    }
    for site, idx in BACK.items():
        result[site + ".won"] = lost & good[idx]
        result[site + ".new"] = a & good[SWAP] & ~good[idx]
        for name, delta in (("runner", fixed), ("end", y[:, :, 0] - y[:, :, 1])):
            failed = lost & (delta[SWAP] <= 0)
            result[site + "." + name + "Failed"] = failed
            result[site + "." + name + "Back"] = failed & (delta[idx] > 0)
            result[site + "." + name + "Only"] = failed & (delta[idx] > 0) & ~good[idx]
    result["common"] = result["late.won"] & result["assistant.won"]
    result["pairOnly"] = result["late.won"] & ~result["assistant.won"]
    result["only61"] = ~result["late.won"] & result["assistant.won"]
    return {k: int(v.sum()) for k, v in result.items()}


def point(v, frozen):
    return [
        float(v[0] - v[1]),
        float(v[0] - frozen),
        int(v[2]),
        float(v[4] - v[5]),
        bool(unique(v)),
    ]


def getword(jobs, part, i, z):
    a = {"post": expand(join(jobs, i, z, lambda row: row["post"]))}
    details = {}
    cases = []
    for stage in p.READS:
        y = join(
            jobs, i, z, lambda row, stage=stage: [row[stage][key] for key in p.NAMES]
        )
        r = join(jobs, i, z, lambda row, stage=stage: row[stage + "Runner"])
        tied = np.stack([job[i][stage + "Tied"][z::2] for job in jobs], 1).ravel()
        details[stage] = events(y, r, tied)
        a[stage] = expand(y[:, :, 0] - y[:, :, 1])
        a["runner" if stage == "live" else "runnerFixed"] = expand(y[:, :, 0] - r)
        if stage == "live":
            good = unique(y)
            won = good[0]
            for n in np.flatnonzero(won & (~good[SWAP] | ~good[BACK["late"]])):
                word = part.words(i)[n][z]
                target = word[part.position(i)]
                check(ord(target) - 33 == y[0, n, 2], "target")
                cases.append(
                    {
                        "word": word,
                        "target": target,
                        "rival": part.rival(i)[n][z],
                        "stem": int(n + 1 + 96 * (i // 12)),
                        "runner": int(y[0, n, 3]),
                        "tiedSecond": bool(tied[n]),
                        "scores": {
                            key: point(y[idx, n], r[idx, n])
                            for key, idx in {"native": 0, "swap": SWAP, **BACK}.items()
                        },
                    }
                )
    check(
        len(cases) == details["live"]["lost"] + details["live"]["late.new"],
        "all losses",
    )
    return a, won, details, cases


def combine(words):
    common = words[0][1] & words[1][1]
    values = {}
    for stage, k in product(p.STAGES, p.EFFECTS):
        pair = np.array([w[0][stage][k] for w in words])
        if stage.startswith("runner"):
            pair = pair * common
        values[stage, k] = pair
    return values, int(common.sum())


def cell(jobs, part, start, q, baseline):
    b, c, _, _ = part.indices(start)
    valid = all(v["ok"] for v in baseline)
    info = {
        "block": b,
        "panel": c,
        "context": part.part,
        "cue": q,
        "originals": baseline,
        "valid": valid,
        "orders": [],
    }
    items = []
    for z in range(2):
        words = [getword(jobs, part, start + 2 * w + q, z) for w in range(2)]
        values, common = combine(words)
        info["orders"].append(
            {
                "common": common,
                "events": [w[2] for w in words],
                "cases": [w[3] for w in words],
            }
        )
        items.append(values)
    paired = {k: (items[0][k] + items[1][k]) / 2 for k in items[0]}
    tests = []
    data = {}
    for ix, values in enumerate([paired, *items]):
        row = {}
        for (stage, name), pair in values.items():
            diffs = contrasts(pair)
            row[stage + "." + name] = assess(diffs, valid)
            if ix == 0:
                data[stage + "." + name] = np.stack(list(diffs.values()), 1)
        tests.append(row)
    info["results"] = tests
    return info, data


def collect(j, root=p.ROOT):
    jobs, meta, probe = verify.load(j, root)
    cells = []
    part = p.Shard(j)
    for start in range(0, 24, 4):
        baseline = [
            core.baseline(jobs, i, z)
            for i, z in product(range(start, start + 4), range(2))
        ]
        for q in range(2):
            cells.append(cell(jobs, part, start, q, baseline))
    return meta, probe, cells


def pool(subset, weights):
    rows = [item[0] for item in subset]
    blocks = np.array([row["block"] for row in rows])
    check(
        len(rows) and np.count_nonzero(blocks == 0) == np.count_nonzero(blocks == 1),
        "independent blocks",
    )
    out = {"n": len(rows), "valid": sum(r["valid"] for r in rows)}
    for key in subset[0][1]:
        records = [row["results"][0][key] for row in rows]
        arrays = np.array([item[1][key] for item in subset])
        matrix = np.vstack([arrays[blocks == b].mean(0) for b in (0, 1)])
        ci = intervals.paired_interval(weights, matrix)
        out[key] = {
            "ci": dict(zip(p.KEYS, ci.tolist(), strict=True)),
            "gates": core.add_fields([x["gates"] for x in records]),
            "split": core.add_fields(
                [part[key]["gates"] for r in rows for part in r["results"][1:]]
            ),
            "positive": core.add_fields(
                [
                    {k: t["positive"]["passed"] for k, t in x["tests"].items()}
                    for x in records
                ]
            ),
            "negative": core.add_fields(
                [
                    {k: t["negative"]["passed"] for k, t in x["tests"].items()}
                    for x in records
                ]
            ),
        }
    obs = [v for row in rows for v in row["orders"]]
    out["common"] = sum(v["common"] for v in obs)
    # Missing paired wins have zero test weight. For interpretation report
    # the mean among measured pairs as well as the all-row signed contrast.
    for stage, effect in product(("runner", "runnerFixed"), p.EFFECTS):
        field = out[stage + "." + effect]
        field["conditional"] = {
            k: (ci[1] * len(obs) * 96 / out["common"] if out["common"] else None)
            for k, ci in field["ci"].items()
        }
    for stage in p.READS:
        out[stage] = core.add_fields([e[stage] for v in obs for e in v["events"]])
    return out


def summarize(parts):
    check(len(parts) == 2, "backgrounds")
    meta, probes, cells = zip(*parts, strict=True)
    check(
        [m["spec"]["block"] for m in meta] == [0, 1]
        and len({h for m in meta for h in m["hashes"].values()}) == 12,
        "sources",
    )
    for k in ("projection", "ranking", "factors", "packs"):
        check(meta[0][k] == meta[1][k], "shared decoder")
    check(meta[0]["spec"]["pairs"] == meta[1]["spec"]["pairs"], "paired prompts")
    allcells = [x for group in cells for x in group]
    rows = [r for r, _ in allcells]
    check(
        [(r["context"], r["block"], r["panel"], r["cue"]) for r in rows]
        == list(product(range(2), range(2), range(3), range(2))),
        "complete grid",
    )
    count = sum(
        2 * len(s["tests"]) for row in rows for t in row["results"] for s in t.values()
    )
    check(count == p.TAILS, "direction count")
    weights = core.draws(p)

    def select(panels, context=(0, 1), cue=(0, 1)):
        return pool(
            [
                (r, d)
                for r, d in allcells
                if r["panel"] in panels and r["context"] in context and r["cue"] in cue
            ],
            weights,
        )

    state = sum(probes).sum((1, 2))
    return {
        "sources": meta,
        "tails": count,
        "rows": rows,
        "probe": state.tolist(),
        "primary": select((0, 2)),
        "panels": [select((c,)) for c in range(3)],
        "byCue": [[select((0, 2), (j,), (q,)) for q in range(2)] for j in range(2)],
    }


if __name__ == "__main__":
    doc = core.old.stable(summarize([collect(j) for j in range(2)]))
    full.atomic(
        p.ROOT / "pivot-diction.json",
        json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
    )
    print(doc["tails"])
    for t in doc["panels"]:
        print(
            t["valid"],
            {k: n for k, n in t["live.lead"]["gates"].items() if n},
            t["live"]["lost"],
        )
