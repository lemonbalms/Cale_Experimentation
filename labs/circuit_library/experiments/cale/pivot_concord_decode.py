"""Compare unedited two-factor reads to actual native conditional weight costs."""

import json

import numpy as np

from experiments.cale import full, lab_plan
from experiments.cale import pivot_concord as p
from experiments.cale import pivot_concord_coding as d
from experiments.cale import pivot_concord_report as main
from experiments.cale import pivot_concord_verify as verify
from experiments.cale.causal_stats import check

EDITS = ("cut", "sixOff", "bothOff", "near", "far")
PRIMARY = ("direction", "aboveFoil", "exact")
core = main.core


def grid(capture):
    check(capture["plan"] == lab_plan.digest(d.PLAN), "coding protocol")
    raw = np.asarray(capture["jobs"])
    check(
        raw.shape == (3, 24, 64, 5, 26)
        and np.isfinite(raw).all()
        and np.max(np.abs(raw.sum(-1))) < 1e-7
        and np.array_equal(raw[:, :, :, 0] + raw[:, :, :, 1], raw[:, :, :, 2]),
        "centered natural readings",
    )
    return (
        raw.reshape(3, 24, 32, 2, 5, 26)
        .transpose(1, 3, 2, 0, 4, 5)
        .reshape(24, 2, 96, 5, 26)
    )


def decompose(x):
    a, b, c, e = x[0, 0], x[0, 1], x[1, 0], x[1, 1]
    m = (a + b + c + e) / 4
    layout = (a + b - c - e) / 4
    query = (a - b + c - e) / 4
    cross = (a - b - c + e) / 4
    for i, z in enumerate((1, -1)):
        for j, q in enumerate((1, -1)):
            check(
                np.allclose(
                    m + z * layout + q * query + z * q * cross,
                    x[i, j],
                    rtol=0,
                    atol=1e-10,
                ),
                "factor reconstruction",
            )
    return layout, query, cross


def decode(x, ids):
    layout, query, cross = decompose(x)
    a, b, f, g = ids.T
    ix = np.arange(len(a))

    def read(v):
        return v[ix, a] - v[ix, b]

    left = cross[ix, a]
    right = cross[ix, b]
    best = np.sum(cross >= left[:, None], axis=1) == 1
    worst = np.sum(cross <= right[:, None], axis=1) == 1
    exact = best & worst
    out = {
        "direction": read(cross),
        "aboveFoil": read(cross) - cross[ix, f] + cross[ix, g],
        "exact": exact.astype(float) - 0.5,
        "layout": read(layout),
        "question": read(query),
    }
    out.update(
        best=best.astype(float),
        worst=worst.astype(float),
        inverted=(
            (np.sum(cross <= left[:, None], axis=1) == 1)
            & (np.sum(cross >= right[:, None], axis=1) == 1)
        ).astype(float),
    )
    return out


def local(grid, i):
    x = grid[i : i + 2].swapaxes(0, 1)
    words = p.words(i)
    ids = np.array([[ord(u) - 65 for u in (a[0], b[0], a[1], a[4])] for a, b in words])
    check(
        ids.shape == (96, 4) and all(len(set(t)) == 4 for t in ids), "endpoint labels"
    )
    return {k: decode(x[:, :, :, n], ids) for n, k in enumerate(d.KEYS)}


def rho(x, y):
    a, b = x - x.mean(), y - y.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / denom) if denom > 0 else None


def gains(jobs, i):
    def gap(j, z, e):
        k = p.arm(e, *p.CORE[0])
        y = core.interleave([job[j]["live"][k] for job in jobs], z)
        return y[:, 0] - y[:, 1]

    return {
        key: np.mean(
            [gap(j, z, "restore") - gap(j, z, e) for j in (i, i + 1) for z in (0, 1)],
            axis=0,
        )
        for key, e in zip(d.KEYS, EDITS, strict=True)
    }


def decisions(tests, c):
    def positive(*keys):
        return all(tests[k]["positive"]["passed"] for k in keys)

    return {
        "decoding": positive(*PRIMARY),
        "prediction": positive("layout" if c == 1 else "direction", "gain", "sameSign"),
    }


def row(grid, jobs, i):
    b, c, w, q = p.indices(i)
    check(q == 0 and p.indices(i + 1) == (b, c, w, 1), "paired question order")
    eligible = all(core.baseline(jobs, j, z)["ok"] for j in (i, i + 1) for z in (0, 1))
    info = local(grid, i)
    losses = gains(jobs, i)
    entries = {}
    data = {}
    for name, v in info.items():
        predictor = v["layout" if c == 1 else "direction"]
        v["gain"] = losses[name]
        v["sameSign"] = (predictor * v["gain"] > 0).astype(float) - 0.5
        tests = core.signed_tests(v, eligible, d.TESTS, p.FAMILY)
        entries[name] = {
            "tests": tests,
            **decisions(tests, c),
            "corr": rho(predictor, v["gain"]),
            "rotation": rho(predictor, np.roll(v["gain"], 24)),
            "stats": {k: float(vv.mean()) for k, vv in v.items()},
        }
        data.update({name + "." + k: values for k, values in v.items()})
    return {
        "i": i,
        "block": b + 1,
        "context": c,
        "word": p.LABELS[w],
        "eligible": eligible,
        "entries": entries,
    }, data


def panel(rows, weights):
    check([r["block"] for r, _ in rows] == [1, 1, 2, 2], "prompt order")
    keys = list(rows[0][1])
    matrix = (
        np.stack([np.stack([v[k] for k in keys], 1) for _, v in rows])
        .reshape(2, 2, 96, -1)
        .mean(1)
        .reshape(192, -1)
    )
    bounds = main.prior.last.paired_interval(weights, matrix)
    entries = {}
    for name in d.KEYS:
        cells = [r["entries"][name] for r, _ in rows]
        entries[name] = {
            "counts": {
                k: [
                    sum(x["tests"][k][side]["passed"] for x in cells)
                    for side in ("positive", "negative")
                ]
                for k in d.TESTS
            },
            "decoding": sum(x["decoding"] for x in cells),
            "prediction": sum(x["prediction"] for x in cells),
            "cellCorr": [x["corr"] for x in cells],
            "rotation": [x["rotation"] for x in cells],
        }
    return {
        "ci": dict(zip(keys, bounds.tolist(), strict=True)),
        "entries": entries,
        "eligible": sum(r["eligible"] for r, _ in rows),
    }


def run(root=p.ROOT):
    path = root / "pivot-673/natural.json"
    capture = json.loads(path.read_bytes())
    jobs, meta = verify.load(root)
    w = meta["weights"]
    check(
        capture["spec"] == meta["spec"]
        and capture["pieces"] == w["pieces"]
        and capture["projection"] == meta["projection"]
        and capture["letters"] == w["alphabet"]["letters"]
        and capture["prefix"]
        == {k: v for k, v in meta["hashes"].items() if k.startswith("prefix-")}
        and np.allclose(capture["spectrum"], w["cos2"], rtol=0, atol=1e-10),
        "natural inputs",
    )
    score = grid(capture)
    rows = [row(score, jobs, i) for i in range(0, p.CELLS, 2)]
    weights = core.draws(p)
    summary = [
        panel([(r, s) for r, s in rows if r["context"] == c], weights) for c in range(3)
    ]
    n = sum(
        len(t)
        for r, _ in rows
        for obj in r["entries"].values()
        for t in obj["tests"].values()
    )
    check(n == d.TAILS, "family")
    return {
        "plan": capture["plan"],
        "hashes": meta["hashes"],
        "source": verify.engine.sha(path.read_bytes()),
        "tails": n,
        "rows": [r for r, _ in rows],
        "summary": summary,
    }


if __name__ == "__main__":
    doc = core.old.stable(run())
    full.atomic(
        p.ROOT / "pivot-concord-coding.json",
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n",
    )
    print(
        [
            {k: (v["decoding"], v["prediction"]) for k, v in panel["entries"].items()}
            for panel in doc["summary"]
        ]
    )
