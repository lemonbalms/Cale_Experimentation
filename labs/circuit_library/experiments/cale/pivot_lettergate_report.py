"""Measure layer-38 crossing, conditional projection groups and physical deletion."""

import json
from math import comb

import numpy as np

from experiments.cale import pivot_lettergate as p
from experiments.cale import pivot_portage_report as prior
from experiments.cale import pivot_relays_report as r
from experiments.cale.causal_stats import check

old = r.v.old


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
    data = (root / f"pivot-766/chain-{j}.json").read_bytes()
    obj = json.loads(data)
    tokens = json.loads((root / "pivot-lettergate-tokens.json").read_bytes())
    ref = json.loads((root / f"pivot-706/prefix-{j}.json").read_bytes())
    check(
        obj["job"] == j
        and obj["artifact"] == p.bundle.SHA
        and obj["spec"]
        == p.spec()
        == json.loads((root / "pivot-lettergate-inputs.json").read_bytes())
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
        energy.shape == (4,) and np.isfinite(energy).all() and (energy > 0).all(),
        "block energy",
    )
    return y, old.sha(data), energy


def sign(x, family=p.FAMILY):
    t = r.stats.sign(x)
    t["pass"] = min(t["means"]) > 0 and t["p"] < 0.025 / family
    return t


def phi(y):
    ans = []
    for bit in (1, 2, 4, 8, 16, 32):
        ans.append(
            float(
                sum(
                    (y[k | bit] - y[k]) / (6 * comb(5, k.bit_count()))
                    for k in range(64)
                    if not k & bit
                )
            )
        )
    check(abs(sum(ans) - 1) < 1e-8, "efficiency")
    return ans


def metric(z, draws):
    x = z[1:65]
    den = (x[63] - x[0]) ** 2
    err = (x - x[63]) ** 2
    after = z[65:].reshape(4, 2, 192)
    removed = den - (after[:, 1] - after[:, 0]) ** 2
    delta = {
        **{str(k): den - err[k] for k in range(64)},
        **{f"d{k}": v for k, v in enumerate(removed)},
    }
    if den.sum() and (draws @ den > 0).all():
        scores = r.values(delta, den, draws)
    else:
        scores = {k: r.stats.ratio(v, den, draws) for k, v in delta.items()}
    tests = {}
    passed = []
    for k in range(1, 63):
        t = {
            "over": sign(den - 2 * err[k]),
            "under": sign(2 * err[63 ^ k] - den),
            "better": sign(err[63 ^ k] - err[k]),
        }
        tests[str(k)] = t
        if den.sum() and all(e["pass"] for e in t.values()):
            passed.append(k)
    deletions = []
    for j, v in enumerate(removed):
        t = {"over": sign(2 * v - den)}
        t.update({str(k): sign(v - u) for k, u in enumerate(removed) if k != j})
        tests[f"d{j}"] = t
        if den.sum() and all(e["pass"] for e in t.values()):
            deletions.append(j)
    return {
        "sse": float(den.sum()),
        "scores": scores,
        "tests": tests,
        "passed": passed,
        "drops": deletions,
        "means": z.mean(1).tolist(),
        "phi": phi([scores[str(k)]["value"] for k in range(64)]) if den.sum() else None,
    }


def transitions(base, changed, goal):
    first, new, end = map(r.prior.identity, (base, changed, goal))
    ok, won, want = map(r.stats.wins, (base, changed, goal))
    a = ok & ~won & (new == 32)
    b = ok & ~want & (end == 32)
    move = (first >= 0) & (end >= 0) & (first != end)
    return {
        "won": int(won.sum()),
        "lost": int((ok & ~won).sum()),
        "gained": int((~ok & won).sum()),
        "ties": int((new < 0).sum()),
        "lostA": int(a.sum()),
        "matchedA": int((a & b).sum()),
        "addedA": int((a & ~b).sum()),
        "same": int(((new == end) & (end >= 0)).sum()),
        "moves": int(move.sum()),
        "matched": int((move & (new == end)).sum()),
        "A": int((new == 32).sum()),
        "U": int((new == 52).sum()),
    }


def cell(z, i, draws):
    lang, role = p.ROWS[i]
    native, hi = z[0], z[64]
    choices = {k: transitions(native, x, hi) for k, x in zip(p.ARMS, z, strict=True)}
    dropped = []
    for j, (a, b) in enumerate(z[65:].reshape(4, 2, 192, 14)):
        elig = prior.eligible(a)
        passed = elig["pass"] and choices[f"drop{j}.0"]["lost"] <= 1
        dropped.append(
            {"accuracy": elig, "intact": passed, "contrast": transitions(a, b, hi)}
        )
    gaps = {"A-ref": 3 * z[..., 9] - z[..., 10:13].sum(-1)}
    if role != "Afirst":
        gaps["A-gold"] = z[..., 9] - z[..., 0]
    metrics = {k: metric(v, draws) for k, v in gaps.items()}
    eligible = prior.eligible(native)

    def common(k):
        return (
            sorted(set.intersection(*(set(v[k]) for v in metrics.values())))
            if eligible["pass"]
            else []
        )

    return {
        "task": lang,
        "role": role,
        "choices": choices,
        "accuracy": eligible,
        "lesions": dropped,
        "metrics": metrics,
        "passed": common("passed"),
        "drops": [j for j in common("drops") if dropped[j]["intact"]],
    }


def joint(rows):
    out = {}
    for k in ("passed", "drops"):
        out[k] = sorted(set.intersection(*(set(w[k]) for w in rows)))
    out["behavior"] = []
    total = sum(a["choices"]["m63"]["lostA"] for a in rows)
    for k in range(1, 63):
        results = [a["choices"][f"m{k}"] for a in rows]
        if (
            total
            and sum(z["matchedA"] for z in results) == total
            and not sum(z["addedA"] for z in results)
        ):
            out["behavior"].append(k)
    return out


def run(root):
    p.bundle.Intervention(root / "pivot-745" / p.bundle.NAME)
    jobs, hashes, energy = zip(*(shard(root, j) for j in range(3)), strict=True)
    check(all(np.array_equal(energy[0], e) for e in energy), "same blocks")
    y = np.stack(jobs).transpose(1, 2, 3, 0, 4).reshape(10, 73, 192, 14)
    draws = r.prior.common.resample_counts(r.stats.old.draws(p))
    rows = [cell(z, i, draws) for i, z in enumerate(y)]
    ok = r.stats.wins(y[:, 0])
    hi = y[:, 64]
    loss = ok & ~r.stats.wins(hi) & (r.prior.identity(hi) == 32)
    a, b = [loss[k : k + 3].any(0).astype(int) for k in (0, 5)]
    t = sign(a - b, 8)
    n = sum(
        len(t)
        for row in rows
        for z in row["metrics"].values()
        for t in z["tests"].values()
    )
    check(n == 3636, "test family")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "energy": energy[0].tolist(),
        "tests": n,
        "rows": rows,
        "replication": {
            "test": t,
            "ko": a.reshape(2, 96).sum(1).tolist(),
            "en": b.reshape(2, 96).sum(1).tolist(),
            "pass": t["pass"]
            and all(rows[k]["accuracy"]["pass"] for k in (0, 1, 2, 5, 6, 7)),
        },
        "joint": {k: joint(rows[j : j + 3]) for k, j in (("ko", 0), ("en", 5))},
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    r.stats.write(p.ROOT / "pivot-lettergate.json", doc)
    print(doc["replication"], doc["joint"])
