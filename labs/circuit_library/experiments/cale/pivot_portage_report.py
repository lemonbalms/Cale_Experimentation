"""Verify replay independently, then separate wording recovery from site dependence."""

import json

import numpy as np

from experiments.cale import pivot_portage as p
from experiments.cale import pivot_relays_report as r
from experiments.cale.causal_stats import check

old = r.v.old
REPLAY = {
    "native": "native",
    **{k: "same." + k for k in ("mean", "negative", "rotation", "swap")},
}


def scores(row, ids):
    y = np.asarray(row["scores"])
    check(
        y.shape == (len(p.ARMS), 64, 11)
        and row["ids"] == ids.tolist()
        and np.isfinite(y).all()
        and old.prior.old.valid(row["nativeHash"]),
        "record",
    )
    old.prior.scores(y[:, :, :9], ids, p.ARMS)
    extra = np.column_stack([ids, np.tile([52, 34], (64, 1))])
    z = y[..., [0, 1, 2, 9, 10]]
    unique = np.ones(extra.shape, dtype=bool)
    for n in (3, 4):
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
        "U and C ranks",
    )
    return y


def shard(root, j):
    data = (root / f"pivot-753/chain-{j}.json").read_bytes()
    obj = json.loads(data)
    tokens = json.loads((root / "pivot-portage-tokens.json").read_bytes())
    ref = json.loads((root / f"pivot-706/prefix-{j}.json").read_bytes())
    check(
        obj["job"] == j
        and obj["artifact"] == p.bundle.SHA
        and obj["spec"]
        == p.spec()
        == json.loads((root / "pivot-portage-inputs.json").read_bytes())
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
    past = (root / f"pivot-745/chain-{j}.json").read_bytes()
    prev = json.loads(past)
    manifest = json.loads((root / "pivot-relays.json").read_bytes())
    check(
        old.sha(past) == manifest["meta"]["shards"][j]
        and all(obj[k] == prev[k] for k in ("prior", "weights", "source")),
        "archive",
    )
    y = np.stack(
        [scores(row, np.array(p.labels(j, i))) for i, row in enumerate(obj["rows"])]
    )
    for i, q in enumerate(p.ANCHORS):
        a = prev["rows"][len(p.p.SOURCE) + q]
        b = obj["rows"][i]
        check(all(a[k] == b[k] for k in ("nativeHash", "ids")), "replay inputs")
        compare(y[i], np.asarray(a["scores"]))
    return y[len(p.ANCHORS) :], old.sha(data)


def compare(current, previous):
    for k, orig in REPLAY.items():
        check(
            np.array_equal(
                current[p.ARMS.index(k)], previous[p.p.ARMS.index(orig), :, :11]
            ),
            "replay " + k,
        )


def margin(z):
    m = z[..., 0] - np.where(z[..., 0] == z[..., 5], z[..., 6], z[..., 5])
    check(np.array_equal(m > 0, r.stats.wins(z)), "strict win")
    return m


def eligible(z):
    q = margin(z).reshape(2, 4, 24)
    n = (q > 0).sum(2)
    lead = q.mean(2)
    return {
        "pass": bool(n.sum(1).min() >= 80 and n.min() >= 17 and lead.min() > 0),
        "quarter": n.tolist(),
        "lead": lead.tolist(),
        "byBlock": n.sum(1).tolist(),
    }


def outcome(home, goal, z):
    a, b = map(r.prior.identity, (home, z))
    ok, win = map(r.stats.wins, (home, z))
    out = {
        "won": int(win.sum()),
        "ties": int((b < 0).sum()),
        "lost": int((ok & ~win).sum()),
        "gained": int((~ok & win).sum()),
        "u": int((b == 52).sum()),
        "lostU": int((ok & ~win & (a == 52)).sum()),
        "newU": int(((b == 52) & (a != 52)).sum()),
        "changed": int(((a >= 0) & (b >= 0) & (a != b)).sum()),
        "rank": float((1 + z[..., 7]).mean()),
        "lead": float(margin(z).mean()),
        "means": {
            k: float((z[..., i] - z[..., j]).mean()) for k, (i, j) in r.GAPS.items()
        },
    }
    if goal is not None:
        c = r.prior.identity(goal)
        move = (a >= 0) & (c >= 0) & (a != c)
        out.update(
            goalChanges=int(move.sum()),
            matched=int((move & (b == c)).sum()),
            same=int(((b == c) & (c >= 0)).sum()),
        )
    return out


def measure(x, goal, kind, draws):
    den = (x["native"] - goal) ** 2
    delta = {k: den - (v - goal) ** 2 for k, v in x.items()}
    if kind == "site":
        tests = {
            "only60": 2 * delta["only60"] - den,
            "without60": den - 2 * delta["only59"],
            "lead": delta["only60"] - delta["only59"],
        }
    else:
        tests = {"over": 2 * delta["mean"] - den}
        tests.update(
            {k: delta["mean"] - delta[k] for k in ("negative", "rotation", "swap")}
        )
    result = {}
    for k, v in tests.items():
        t = r.stats.sign(v)
        t["pass"] = bool(
            den.sum() > 0 and min(t["means"]) > 0 and t["p"] < 0.025 / p.FAMILY
        )
        result[k] = t
    values = {k: r.stats.ratio(v, den, draws) for k, v in delta.items()}
    return {
        "den": float(den.sum()),
        "tests": result,
        "values": values,
        "pass": all(t["pass"] for t in result.values()),
    }


def cell(y, i, draws):
    task, role, side = p.FRESH[i]
    tab = dict(zip(p.ARMS, y[i], strict=True))
    home = tab["native"]
    goal = y[i ^ 1, 0] if task in ("en", "py") else None
    targets = {"site": tab["mean"]}
    if goal is not None:
        check(p.FRESH[i ^ 1] == (task, role, 1 - side), "word pairing")
        targets["word"] = goal
    metrics = {}
    for kind, z in targets.items():
        metrics[kind] = {}
        for name in ["U-C"] if role == "answer" else ["U-C", "gold-U"]:
            a, b = r.GAPS[name]
            x = {k: q[..., a] - q[..., b] for k, q in tab.items()}
            metrics[kind][name] = measure(x, z[..., a] - z[..., b], kind, draws)
    accuracy = eligible(home)
    return {
        "task": task,
        "role": role,
        "side": side,
        "accuracy": accuracy,
        "metrics": metrics,
        "choices": {k: outcome(home, goal, q) for k, q in tab.items()},
        "pass": {
            k: accuracy["pass"] and all(t["pass"] for t in v.values())
            for k, v in metrics.items()
        },
    }


def run(root):
    p.bundle.Intervention(root / "pivot-745" / p.bundle.NAME)
    raw, hashes = zip(*(shard(root, j) for j in range(3)), strict=True)
    y = (
        np.stack(raw)
        .transpose(1, 2, 3, 0, 4)
        .reshape(len(p.FRESH), len(p.ARMS), 192, 11)
    )
    draws = r.prior.common.resample_counts(r.stats.old.draws(p))
    rows = [cell(y, i, draws) for i in range(len(p.FRESH))]
    passed = {}
    for row in rows:
        key = row["task"] + "." + row["role"]
        flags = passed.setdefault(key, dict.fromkeys(row["pass"], True))
        for k, ok in row["pass"].items():
            flags[k] &= ok
    n = sum(
        len(z["tests"])
        for row in rows
        for t in row["metrics"].values()
        for z in t.values()
    )
    check(n == 161 and n < p.FAMILY, "test family")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "artifact": p.bundle.SHA,
        "tests": n,
        "replayed": [len(p.ANCHORS) * 192, len(REPLAY), 11],
        "rows": rows,
        "passed": passed,
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    r.stats.write(p.ROOT / "pivot-portage.json", doc)
    print(doc["passed"])
