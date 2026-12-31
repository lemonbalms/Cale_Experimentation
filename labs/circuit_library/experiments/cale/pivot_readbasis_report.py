"""Frozen directions, individual projections and strict unseen-item choices."""

import json

import numpy as np

from experiments.cale import pivot_lettergate_report as ref
from experiments.cale import pivot_readbasis as p
from experiments.cale import pivot_readpair_boundary as boundary
from experiments.cale.causal_stats import check

r = ref.r
old = ref.old
assert p.FAMILY == ref.p.FAMILY


def scores(row, ids):
    y = np.asarray(row["scores"])
    check(
        y.shape == (len(p.ARMS), 64, 14)
        and row["ids"] == ids.tolist()
        and np.isfinite(y).all()
        and old.prior.old.valid(row["nativeHash"]),
        "record",
    )
    old.prior.scores(y[:, :, :9], ids, p.ARMS)
    extra = np.column_stack([ids, np.tile([32, 33, 34, 35, 52], (64, 1))])
    z = y[..., [0, 1, 2, 9, 10, 11, 12, 13]]
    unique = np.ones(extra.shape, dtype=bool)
    for n in range(3, 8):
        same = extra[:, :n] == extra[:, n, None]
        unique[:, n] = ~same.any(1)
        check((~same | (z[..., :n] == z[..., n, None])).all(), "duplicated score")
    check(
        np.where(
            y[..., 3, None] == extra, z == y[..., 5, None], z <= y[..., 6, None]
        ).all()
        and ((y[..., 4, None] != extra) | (z == y[..., 6, None])).all()
        and (((z > z[..., :1]) & unique).sum(-1) <= y[..., 7]).all()
        and (((z == z[..., :1]) & unique).sum(-1) <= y[..., 8]).all(),
        "A through D and U ranks",
    )
    return y


def shard(root, j, anchor):
    data = (root / f"pivot-791/chain-{j}.json").read_bytes()
    obj = json.loads(data)
    tokens = json.loads((root / "pivot-readbasis-tokens.json").read_bytes())
    ref = json.loads((root / f"pivot-706/prefix-{j}.json").read_bytes())
    check(
        obj["job"] == j
        and obj["artifact"] == p.bundle.SHA
        and obj["spec"]
        == p.spec()
        == json.loads((root / "pivot-readbasis-inputs.json").read_bytes())
        and obj["tokens"] == tokens[j]
        and len(set(tokens)) == 3
        and all(old.prior.old.valid(t) for t in tokens)
        and all(obj[k] == ref[k] for k in ("prior", "weights", "source"))
        and obj["permutation_layers"] == obj["undo_layers"] == len(obj["fold"]) == 40
        and len(obj["rows"]) == p.N,
        "provenance",
    )
    for n, (actual, full, audits, back) in zip(p.CALLS, obj["fold"], strict=True):
        check(
            n == actual == audits + 1 and full == 1 and 0 <= back <= n, "expert calls"
        )
    y = np.stack(
        [scores(a, np.array(p.labels(j, i))) for i, a in enumerate(obj["rows"])]
    )
    check(np.array_equal(y[:, 0], y[:, 1]), "low replay")
    check(
        obj["weights"]["source38"]
        == "4ba3386f55e836b3ffb1dcaeb21193b02972d995ef3e4f8ac189d495679592f0",
        "output weights",
    )
    disk = obj["archive"]
    check(
        disk["bytes"] == 16384
        and all(old.prior.old.valid(disk[k]) for k in ("sha", "slice")),
        "mean file",
    )
    geometry = np.asarray(obj["geometry"])
    check(
        geometry.shape == (p.N, 64, 5)
        and np.isfinite(geometry).all()
        and (geometry[:, :, :4] >= 0).all()
        and np.allclose(
            geometry[:, :, 0],
            geometry[:, :, 1] + geometry[:, :, 2],
            atol=1e-10,
            rtol=1e-10,
        )
        and abs(geometry[0, :, 4].mean() - 1) < 1e-6,
        "orthogonal",
    )
    anchor_scores = dict(zip(p.prior.ARMS, anchor["scores"], strict=True))
    check(
        anchor["nativeHash"] == obj["rows"][0]["nativeHash"]
        and all(
            np.array_equal(z, anchor_scores[k])
            for z, k in zip(y[0], p.ARMS, strict=True)
            if k in anchor_scores
        ),
        "held out extraction",
    )
    check(
        np.array_equal(y[:, p.ARMS.index("m48")], y[:, p.ARMS.index("undo.1")]),
        "inverse",
    )
    return y[1:], old.sha(data), disk, geometry[1:]


def summary(gain, den, draws):
    if (draws @ den > 0).all():
        return r.values(gain, den, draws)
    return {k: r.stats.ratio(v, den, draws) for k, v in gain.items()}


def metric(z, draws):
    v = dict(zip(p.ARMS, z, strict=True))
    high = v["m63"]
    low = v["m48"]
    full = v["only.p2.1"]
    removed = v["rest.p2.1"]
    energy = (full - low) ** 2
    back = (high - removed) ** 2
    den = (high - v["native"]) ** 2
    front = {
        k: energy - (v[k] - full) ** 2
        for k in ("mean.p2.1", "meanrot.1", "project.1", "perp.1", "swapdelta.1")
    }
    undo = {
        k: back - (v[k] - removed) ** 2
        for k in ("remove.p2.1", "removeproj.1", "drop.p2.1")
    }
    errs = (high - low) ** 2
    directions = {k: errs - (v[f"mean.{k}.1"] - high) ** 2 for k in p.PAIRS}
    cuts = {}
    for k in p.PAIRS:
        cuts[f"drop.{k}"] = den - (v[f"drop.{k}.1"] - v[f"drop.{k}.0"]) ** 2
        cuts[f"rest.{k}"] = den - (v[f"rest.{k}.1"] - v["native"]) ** 2
    a, b = front["project.1"], front["perp.1"]
    mean = front["mean.p2.1"]
    tests = {
        "mean": {
            "over": ref.sign(2 * mean - energy),
            "rot": ref.sign(mean - front["meanrot.1"]),
        },
        "axis": {
            "over": ref.sign(2 * a - energy),
            "under": ref.sign(energy - 2 * b),
            "lead": ref.sign(a - b),
        },
        "subtract": {"over": ref.sign(2 * undo["remove.p2.1"] - back)},
        "subtractAxis": {"over": ref.sign(2 * undo["removeproj.1"] - back)},
        "specific": {
            k: ref.sign(directions["p2"] - x)
            for k, x in directions.items()
            if k != "p2"
        },
    }
    for kind in ("drop", "rest"):
        tests[kind] = {
            k: ref.sign(cuts[kind + ".p2"] - cuts[kind + "." + k])
            for k in p.PAIRS
            if k != "p2"
        }
    return {
        "forward": summary(front, energy, draws),
        "reverse": summary(undo, back, draws),
        "directions": summary(directions, errs, draws),
        "cuts": summary(cuts, den, draws),
        "rank": 1
        + sum(int(x.sum() > directions["p2"].sum()) for x in directions.values()),
        "tests": tests,
        "passed": sorted(
            k for k, t in tests.items() if all(v["pass"] for v in t.values())
        ),
    }


def cell(i, z, g, draws):
    task, role = p.ROWS[i + 1]
    a, b = z[0], z[3]
    check(p.ARMS[3] == "m63", "order")
    metrics = {"A-ref": metric(3 * z[..., 9] - z[..., 10:13].sum(-1), draws)}
    if role != "Afirst":
        metrics["A-gold"] = metric(z[..., 9] - z[..., 0], draws)
    choices = {k: ref.transitions(a, x, b) for k, x in zip(p.ARMS, z, strict=True)}
    return {
        "task": task,
        "role": role,
        "choices": choices,
        "metrics": metrics,
        "accuracy": ref.prior.eligible(a),
        "fraction": float(g[:, 1].sum() / g[:, 0].sum()),
        "meanR": float(1 - g[:, 3].sum() / g[:, 0].sum()),
        "scale": np.quantile(g[:, 4], [0.025, 0.5, 0.975]).tolist(),
    }


def behavior(v):
    home, high = v["native"], v["m63"]
    ok = r.stats.wins(home)
    gold = r.stats.wins(high)
    crossed = ok & (r.prior.identity(high) == 32)
    n = int(crossed.sum())
    cuts = {}
    tests = {}
    for mode in ("rest", "drop", "remove"):
        rescued = {}
        for k in p.PAIRS:
            name = f"{mode}.{k}"
            x = v[name + ".1"]
            yes = r.stats.wins(x)
            restored = crossed & yes
            rescued[k] = restored.any(0).astype(int)
            lost = int((ok & gold & ~yes).sum())
            harmed = (
                int((ok & ~r.stats.wins(v["drop." + k + ".0"])).sum())
                if mode == "drop"
                else 0
            )
            cuts[name] = {
                "rescued": int(restored.sum()),
                "sets": int(rescued[k].sum()),
                "new": lost,
                "nativeLost": harmed,
                "remaining": int((crossed & (r.prior.identity(x) == 32)).sum()),
                "pass": bool(n and n == restored.sum() and not lost and not harmed),
            }
        tests[mode] = {
            k: ref.sign(rescued["p2"] - a) for k, a in rescued.items() if k != "p2"
        }
    return {
        "baseline": int(ok.sum()),
        "aLoss": n,
        "sets": int(crossed.any(0).sum()),
        "cuts": cuts,
        "tests": tests,
        "selective": sorted(
            k
            for k, t in tests.items()
            if all(z["pass"] for z in t.values()) and cuts[k + ".p2"]["pass"]
        ),
    }


def joint(rows, z):
    v = {k: z[:, i] for i, k in enumerate(p.ARMS)}
    doc = boundary.boundary(v)
    prob = behavior(v)
    eligible = all(t["accuracy"]["pass"] for t in rows)
    passed = (
        sorted(
            set.intersection(
                *(set(m["passed"]) for t in rows for m in t["metrics"].values())
            )
        )
        if eligible
        else []
    )
    predictions = {}
    gaps = {k: y[..., 9] - y[..., 0] for k, y in v.items() if k != "m63"}
    for k in ("separate", *p.PAIRS):
        labels = (
            ["only.h2.1", "only.h3.1", "rest.p2.1"]
            if k == "separate"
            else [f"only.{k}.1", f"rest.{k}.1"]
        )
        pred = boundary.predict(gaps, labels)
        actual = v["m63"]
        win = r.stats.wins(v["native"])
        hits = boundary.events(
            pred, (r.prior.identity(actual) == 32).astype(float), win
        )
        raw = doc["result"][k]["raw"]
        predictions[k] = {
            "strict": hits,
            "predictedTies": int(((pred == 0) & win).sum()),
            "actualGoldTies": int(((actual[..., 9] == actual[..., 0]) & win).sum()),
            "pass": bool(eligible and raw[0] and not raw[2] and not raw[3]),
            "strictPass": bool(eligible and hits[0] and not hits[2] and not hits[3]),
        }
    return {
        "passed": passed,
        "eligibility": eligible,
        "choices": prob,
        "additive": doc,
        "predictions": predictions,
    }


def run(root):
    raw = (root / "pivot-781/chain-0.json").read_bytes()
    compare = json.loads((root / "pivot-readpair.json").read_bytes())
    check(
        old.sha(raw) == compare["hashes"][0] and compare["spec"] == p.prior.spec(),
        "fixed anchor",
    )
    anchor = json.loads(raw)["rows"][0]
    jobs, hashes, files, features = zip(
        *(shard(root, j, anchor) for j in range(3)), strict=True
    )
    check(files[0] == files[1] == files[2], "independent file reconstruction")
    y = np.stack(jobs, axis=3).reshape(15, len(p.ARMS), 192, 14)
    geo = np.stack(features, axis=2).reshape(15, 192, 5)
    draws = r.prior.common.resample_counts(r.stats.old.draws(p))
    rows = [cell(i, z, geo[i], draws) for i, z in enumerate(y)]
    result = {
        task: joint(rows[i : i + 3], y[i : i + 3])
        for i, task in ((0, "ko"), (5, "en"), (10, "ko2"))
    }
    n = sum(
        len(t)
        for row in rows
        for m in row["metrics"].values()
        for t in m["tests"].values()
    )
    n += sum(len(t) for q in result.values() for t in q["choices"]["tests"].values())
    check(n == 1539 and n < p.FAMILY, "multiplicity")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "tests": n,
        "anchor": old.sha(raw),
        "archive": files[0],
        "rows": rows,
        "joint": result,
        "replicated": sorted(
            set(result["ko"]["passed"]) & set(result["ko2"]["passed"])
        ),
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    r.stats.write(p.ROOT / "pivot-readbasis.json", doc)
    print(doc["archive"], doc["replicated"])
    for lang, z in doc["joint"].items():
        print(
            lang,
            z["eligibility"],
            z["passed"],
            z["choices"]["aLoss"],
            z["additive"]["result"]["separate"]["raw"],
        )
