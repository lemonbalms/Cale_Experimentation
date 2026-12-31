"""Preregistered pair comparisons, physical controls and two margin analyses."""

import json

import numpy as np

from experiments.cale import pivot_lettergate_report as ref
from experiments.cale import pivot_readpair as p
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


def shard(root, j):
    data = (root / f"pivot-781/chain-{j}.json").read_bytes()
    obj = json.loads(data)
    tokens = json.loads((root / "pivot-readpair-tokens.json").read_bytes())
    ref = json.loads((root / f"pivot-706/prefix-{j}.json").read_bytes())
    check(
        obj["job"] == j
        and obj["artifact"] == p.bundle.SHA
        and obj["spec"]
        == p.spec()
        == json.loads((root / "pivot-readpair-inputs.json").read_bytes())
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
    energy = np.array(obj["energy"])
    check(
        energy.shape == (32,) and np.isfinite(energy).all() and (energy > 0).all(),
        "block energy",
    )
    disk = obj["archive"]
    swaps = np.asarray(obj["swaps"])
    check(
        old.prior.old.valid(disk["sha"])
        and disk["bytes"] == 512 * disk["rows"]
        and disk["rows"] > 0,
        "private archive",
    )
    check(
        swaps.shape == (2 * p.N, 2)
        and np.isfinite(swaps).all()
        and (swaps >= 0).all()
        and ((swaps[:, 0] > 0) == (swaps[:, 1] > 0)).all(),
        "swap audit",
    )
    return y, old.sha(data), energy, disk, swaps


def metric(z, draws):
    v = dict(zip(p.ARMS, z, strict=True))
    den = (v["m63"] - v["m0"]) ** 2
    gain = {k: den - (v[k] - v["m63"]) ** 2 for k in (*p.ARMS[:5], *p.CROSS)}
    drops = {k: den - (v[f"drop.{k}.1"] - v[f"drop.{k}.0"]) ** 2 for k in p.EDIT}
    all_values = {**gain, **drops}
    scores = (
        r.values(all_values, den, draws)
        if (draws @ den > 0).all()
        else {k: r.stats.ratio(t, den, draws) for k, t in all_values.items()}
    )
    tests = {}
    for k in ("group", "p2"):
        a, b = gain[f"only.{k}.1"], gain[f"rest.{k}.0"]
        tests[k] = {
            "over": ref.sign(2 * a - den),
            "under": ref.sign(den - 2 * b),
            "lead": ref.sign(a - b),
        }
    target = gain["only.p2.1"]
    tests["p2"]["over48"] = ref.sign(target - gain["m48"])
    tests["drop"] = {"over": ref.sign(2 * drops["p2"] - den)}
    for k in (*p.PAIRS, "h2", "h3"):
        if k != "p2":
            tests["p2"][k] = ref.sign(target - gain[f"only.{k}.1"])
            tests["drop"][k] = ref.sign(drops["p2"] - drops[k])
    good = {
        k: bool(den.sum() and all(e["pass"] for e in d.values()))
        for k, d in tests.items()
    }
    return {
        "sse": float(den.sum()),
        "scores": scores,
        "tests": tests,
        "passed": good,
        "interaction": float(
            (v["only.p2.1"] - v["only.h2.1"] - v["only.h3.1"] + v["m48"]).mean()
        ),
        "rank": 1 + sum(int(gain[f"only.{k}.1"].sum() > target.sum()) for k in p.PAIRS),
        "dropRank": 1 + sum(int(drops[k].sum() > drops["p2"].sum()) for k in p.PAIRS),
    }


def cell(z, i, draws):
    lang, role = p.ROWS[i]
    v = dict(zip(p.ARMS, z, strict=True))
    a = v["native"]
    b = v["m63"]
    choice = {k: ref.transitions(a, x, b) for k, x in v.items()}
    lesions = {}
    for k in p.EDIT:
        low, high = v[f"drop.{k}.0"], v[f"drop.{k}.1"]
        elig = ref.prior.eligible(low)
        lesions[k] = {
            "accuracy": elig,
            "intact": elig["pass"] and choice[f"drop.{k}.0"]["lost"] <= 1,
            "contrast": ref.transitions(low, high, b),
        }
    metrics = {"A-ref": metric(3 * z[..., 9] - z[..., 10:13].sum(-1), draws)}
    if role != "Afirst":
        metrics["A-gold"] = metric(z[..., 9] - z[..., 0], draws)
    return {
        "task": lang,
        "role": role,
        "accuracy": ref.prior.eligible(a),
        "choices": choice,
        "lesions": lesions,
        "metrics": metrics,
    }


def joint(rows):
    passed = {}
    ok = all(row["accuracy"]["pass"] for row in rows)
    for k in ("group", "p2", "drop"):
        passed[k] = ok and all(
            m["passed"][k] for row in rows for m in row["metrics"].values()
        )
    passed["drop"] &= all(row["lesions"]["p2"]["intact"] for row in rows)
    n = sum(t["choices"]["m63"]["lostA"] for t in rows)
    strict = []
    for k in (*p.CROSS, "m15", "m48"):
        tot = [a["choices"][k] for a in rows]
        if (
            ok
            and n
            and n == sum(r["matchedA"] for r in tot)
            and not sum(r["addedA"] for r in tot)
        ):
            strict.append(k)
    return {"passed": passed, "eligible": ok, "lostA": n, "exact": strict}


def contrast(a, b):
    x, y = (z.any(0).astype(int) for z in (a, b))
    return {
        "ko": x.reshape(2, 96).sum(1).tolist(),
        "en": y.reshape(2, 96).sum(1).tolist(),
        "test": ref.sign(x - y, 8),
    }


def aligned(z, bias):
    # The strongest non-A token is top-2 if and only if A occupies the first slot.
    y = np.where(z[..., 3] == 32, z[..., 6], z[..., 5])
    return z[..., 9] + bias - y


def match(x, y):
    a, b = (np.argsort(v, kind="stable") for v in (x, y))
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        diff = x[a[i]] - y[b[j]]
        if abs(diff) <= p.CALIPER:
            out.append((int(a[i]), int(b[j])))
            i += 1
            j += 1
        elif diff < 0:
            i += 1
        else:
            j += 1
    return out


def natural(gaps, wins, loss):
    both = wins.all(0)
    err = np.abs(gaps[0] - gaps[1])
    lo = gaps.max(0) <= 4
    out = []
    for b in (0, 96):
        s = slice(b, b + 96)
        row = {}
        for k, flag in (
            ("all", both),
            ("exact", both & (err == 0)),
            ("close", both & (err <= p.CALIPER)),
            ("low", both & lo & (err <= p.CALIPER)),
        ):
            z = flag[:, s]
            row[k] = {
                "items": int(z.sum()),
                "sets": int(z.any(0).sum()),
                "loss": [int(q[z].sum()) for q in loss[:, :, s]],
            }
        counts = np.zeros(6, dtype=int)
        for role in range(3):
            a, c = (np.flatnonzero(t[role, s]) + b for t in wins)
            x, y = gaps[0, role, a], gaps[1, role, c]
            for i, j in match(x, y):
                l = int(loss[0, role, a[i]])
                r = int(loss[1, role, c[j]])
                low = int(max(x[i], y[j]) <= 4)
                counts += [1, l, r, low, l * low, r * low]
        row["sorted"] = counts.tolist()
        row["lowOriginal"] = [
            int(((g[:, s] <= 4) & w[:, s]).sum())
            for g, w in zip(gaps, wins, strict=True)
        ]
        out.append(row)
    return {"blocks": out, "enough": all(a["low"]["sets"] >= 20 for a in out)}


def margin(y):
    # Keep the matching layout [prompt,role,set,score] and one vote per stem.
    f = np.stack([y[:3], y[5:8]])
    v = {name: f[:, :, i] for i, name in enumerate(p.ARMS)}
    base = v["native"]
    ok = r.stats.wins(base)
    loss = ok & (r.prior.identity(v["m63"]) == 32)
    common = ok.all(0)
    gaps = base[..., 0] - base[..., 9]
    result = {
        "natural": natural(gaps, ok, loss),
        "test": contrast(*loss),
        "calibration": {},
    }
    for g in p.GAPS:
        bias = gaps - g
        check((aligned(base, bias)[:, common] == -g).all(), "aligned native margin")
        tab = {}
        for k, z in v.items():
            d = aligned(z, bias)
            m = common & (d > 0)
            ties = common & (d == 0)
            tab[k] = {
                "wins": m.sum((1, 2)).tolist(),
                "ties": ties.sum((1, 2)).tolist(),
                "sets": m.any(1).sum(1).tolist(),
            }
            if k == "m63" and g == 4:
                result["test4"] = contrast(*m)
        result["calibration"][str(g)] = tab
    return result


def run(root):
    p.bundle.Intervention(root / "pivot-745" / p.bundle.NAME)
    shards, hashes, energies, files, audits = zip(
        *(shard(root, j) for j in range(3)), strict=True
    )
    check(
        all(np.array_equal(energies[0], e) for e in energies)
        and all(k == files[0] for k in files),
        "same checkpoint",
    )
    y = np.stack(shards).transpose(1, 2, 3, 0, 4).reshape(p.N, len(p.ARMS), 192, 14)
    draws = r.prior.common.resample_counts(r.stats.old.draws(p))
    rows = [cell(z, i, draws) for i, z in enumerate(y)]
    n = sum(
        len(d)
        for row in rows
        for m in row["metrics"].values()
        for d in m["tests"].values()
    )
    check(n == 756 and n < p.FAMILY, "test count")
    swaps = np.concatenate(audits)
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "energy": energies[0].tolist(),
        "archive": files[0],
        "swap": {
            "unequal": int((swaps[:, 0] > 0).sum()),
            "maxAbs": float(swaps[:, 1].max()),
            "elements": int(swaps[:, 0].sum()),
        },
        "rows": rows,
        "tests": n,
        "joint": {"ko": joint(rows[:3]), "en": joint(rows[5:8])},
        "margin": margin(y),
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    r.stats.write(p.ROOT / "pivot-readpair.json", doc)
    print(doc["joint"], doc["margin"]["natural"], doc["margin"]["test4"])
