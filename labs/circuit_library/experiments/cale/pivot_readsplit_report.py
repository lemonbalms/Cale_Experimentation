"""Independent score confirmation, localized suppressions and head-specific exchanges."""

import json

import numpy as np

from experiments.cale import pivot_lettergate_report as ref
from experiments.cale import pivot_readsplit as p
from experiments.cale.causal_stats import check

r = ref.r
old = ref.old
frozen = np.array(
    [539.5, 764.625, 531.5625, 0, 489.125, 182.375, 371, 174.5, 0, 155.25]
)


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
    data = (root / f"pivot-776/chain-{j}.json").read_bytes()
    obj = json.loads(data)
    tokens = json.loads((root / "pivot-readsplit-tokens.json").read_bytes())
    ref = json.loads((root / f"pivot-706/prefix-{j}.json").read_bytes())
    check(
        obj["job"] == j
        and obj["artifact"] == p.bundle.SHA
        and obj["spec"]
        == p.spec()
        == json.loads((root / "pivot-readsplit-inputs.json").read_bytes())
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


def extended(y, draws, prior):
    vals = dict(zip(p.ARMS, y, strict=True))
    den = (vals["m63"] - vals["native"]) ** 2
    err = lambda a: (vals[a] - vals["m63"]) ** 2
    gain = {k: den - err(k) for k in p.SINGLE}
    masks = {
        mode + str(j): den - (vals[f"{mode}{j}.1"] - vals[f"{mode}{j}.0"]) ** 2
        for mode in ("last", "prefix")
        for j in range(4)
    }
    evidence = {**masks, **gain}
    scores = (
        r.values(evidence, den, draws)
        if (draws @ den > 0).all()
        else {k: r.stats.ratio(v, den, draws) for k, v in evidence.items()}
    )
    tests = {}
    for mode, other in (("last", "prefix"), ("prefix", "last")):
        for j in range(4):
            name = f"{mode}{j}"
            z = masks[name]
            signals = {"over": 2 * z - den, "scope": z - masks[f"{other}{j}"]}
            signals.update(
                {f"vs{l}": z - masks[f"{mode}{l}"] for l in range(4) if j != l}
            )
            tests[name] = {k: ref.sign(v) for k, v in signals.items()}
    for j in range(32):
        a = gain[f"add{j}"]
        b = gain[f"omit{j}"]
        signals = {
            "over": 2 * a - den,
            "under": den - 2 * b,
            "lead": a - b,
            "over48": a - den + err("m48"),
        }
        signals.update({f"vs{l}": a - gain[f"add{l}"] for l in range(32) if l != j})
        tests[f"add{j}"] = {k: ref.sign(v) for k, v in signals.items()}
    prior.update(
        extended=scores,
        matches=tests,
        leaders=[
            k
            for k, t in tests.items()
            if den.sum() and all(a["pass"] for a in t.values())
        ],
    )


def risks(z, number):
    a = z[0]
    native = r.stats.wins(a)
    low = a[:, 0] - a[:, 9]
    predict = native & (low * 192 < frozen[number])
    lost = native & (r.prior.identity(z[64]) == 32)
    tied = native & (z[64, :, 9] == z[64, :, 5]) & (z[64, :, 5] == z[64, :, 6])
    out = {
        "sum": float(frozen[number]),
        "tp": int((lost & predict).sum()),
        "fp": int((~lost & predict).sum()),
        "fn": int((lost & ~predict).sum()),
        "tn": int((native & ~lost & ~predict).sum()),
        "tieA": int(tied.sum()),
    }
    for name, gap in (("gapA", low), ("margin", a[:, 0] - a[:, 6])):
        out[name] = [
            [int((b & k).sum()) for k in (native, lost, predict, tied)]
            for b in (gap <= 4, (gap > 4) & (gap <= 6), gap > 6)
        ]
    return out


def cell(z, i, draws):
    doc = ref.cell(z[:73], i, draws)
    table = dict(zip(p.ARMS, z, strict=True))
    for k in (*p.SPLIT, *p.SINGLE):
        doc["choices"][k] = ref.transitions(z[0], table[k], z[64])
    lesions = {}
    for k in p.SPLIT[::2]:
        a, b = table[k], table[k[:-1] + "1"]
        ok = ref.prior.eligible(a)
        lesions[k[:-2]] = {
            "intact": ok["pass"] and doc["choices"][k]["lost"] <= 1,
            "accuracy": ok,
            "contrast": ref.transitions(a, b, z[64]),
        }
    doc["sites"] = lesions
    if i % 5 < 3:
        doc["risks"] = risks(z, i)
    for k, val in doc["metrics"].items():
        a = (
            3 * z[..., 9] - z[..., 10:13].sum(-1)
            if k == "A-ref"
            else z[..., 9] - z[..., 0]
        )
        extended(a, draws, val)
    leaders = set.intersection(*(set(v["leaders"]) for v in doc["metrics"].values()))
    doc["leaders"] = sorted(
        k
        for k in leaders
        if doc["accuracy"]["pass"] and (k not in lesions or lesions[k]["intact"])
    )
    return doc


def run(root):
    p.bundle.Intervention(root / "pivot-745" / p.bundle.NAME)
    shards, hashes, energies = zip(*(shard(root, j) for j in range(3)), strict=True)
    check(all(np.array_equal(energies[0], e) for e in energies), "same energy")
    y = np.stack(shards).transpose(1, 2, 3, 0, 4).reshape(p.N, len(p.ARMS), 192, 14)
    draws = r.prior.common.resample_counts(r.stats.old.draws(p))
    rows = [cell(z, i, draws) for i, z in enumerate(y)]
    ok = r.stats.wins(y[:, 0])
    lost = ok & (r.prior.identity(y[:, 64]) == 32)
    a, b = [lost[k : k + 3].any(0).astype(int) for k in (0, 5)]
    t = ref.sign(a - b, 8)
    joint = {}
    for group, subset in (("ko", rows[:3]), ("en", rows[5:8])):
        info = ref.joint(subset)
        info["leaders"] = sorted(set.intersection(*(set(z["leaders"]) for z in subset)))
        info["primary"] = 49 in info["passed"]
        info["exact"] = 49 in info["behavior"]
        joint[group] = info
    count = sum(
        len(d)
        for row in rows
        for m in row["metrics"].values()
        for family in ("tests", "matches")
        for d in m[family].values()
    )
    check(count == 24516 and count < p.FAMILY, "family")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "energy": energies[0].tolist(),
        "rows": rows,
        "tests": count,
        "joint": joint,
        "test": t,
        "lossSets": [q.reshape(2, 96).sum(1).tolist() for q in (a, b)],
    }


if __name__ == "__main__":
    d = run(p.ROOT)
    r.stats.write(p.ROOT / "pivot-readsplit.json", d)
    print(d["joint"], d["test"])
