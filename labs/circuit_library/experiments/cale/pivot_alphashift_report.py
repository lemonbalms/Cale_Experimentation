"""Confirm inappropriate A answers without treating repeated stems as independent."""

import json

import numpy as np

from experiments.cale import pivot_alphashift as p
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
    data = (root / f"pivot-757/chain-{j}.json").read_bytes()
    obj = json.loads(data)
    tokens = json.loads((root / "pivot-alphashift-tokens.json").read_bytes())
    ref = json.loads((root / f"pivot-706/prefix-{j}.json").read_bytes())
    check(
        obj["job"] == j
        and obj["artifact"] == p.bundle.SHA
        and obj["spec"]
        == p.spec()
        == json.loads((root / "pivot-alphashift-inputs.json").read_bytes())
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
    return y, old.sha(data)


def test(x, family=p.FAMILY):
    s = r.stats.sign(x)
    s["pass"] = min(s["means"]) > 0 and s["p"] < 0.025 / family
    return s


def estimate(x, den, arms, draws):
    red = {k: den - (v - x) ** 2 for k, v in arms.items()}
    if not den.sum() or (draws @ den == 0).any():
        values = {k: r.stats.ratio(v, den, draws) for k, v in red.items()}
    else:
        values = r.values(red, den, draws)
    return red, values


def metric(arr, draws):
    a = dict(zip(p.ARMS, arr, strict=True))
    result = {"means": {k: float(v.mean()) for k, v in a.items()}}
    flags = {}
    n = 0
    for k, controls in (
        ("mean", ("native", "negative", "rotation", "swap", "only59")),
        ("only60", ("native", "minus60", "orth60", "only59")),
    ):
        z = {c: test(a[k] - a[c]) for c in controls}
        result[k] = z
        n += len(z)
        flags[k] = all(v["pass"] for v in z.values())
    for key, dest, pairs in (
        ("position", "mean", [("only60", "only59")]),
        (
            "routes",
            "only60",
            [
                (f"{s}{i}", f"{other}{i}")
                for i in p.CUTS
                for s, other in (("last", "prefix"), ("prefix", "last"))
            ],
        ),
    ):
        den = (a["native"] - a[dest]) ** 2
        red, values = estimate(a[dest], den, a, draws)
        tests = {}
        for k, c in pairs:
            z = {
                "over": test(2 * red[k] - den),
                "under": test(den - 2 * red[c]),
                "lead": test(red[k] - red[c]),
            }
            n += len(z)
            flags[key if key == "position" else k] = bool(
                den.sum() and all(t["pass"] for t in z.values())
            )
            tests[k] = z
        result[key] = {"scores": values, "tests": tests, "den": float(den.sum())}
    return dict(result, flags=flags, tests=n)


def losses(y):
    ids = r.prior.identity(y)
    correct = r.stats.wins(y)
    return correct[:, 0:1] & ~correct & (ids == 32)


def choices(arms, bad):
    now = r.stats.wins(arms)
    best = r.prior.identity(arms)
    out = {}
    for j, key in enumerate(p.ARMS):
        out[key] = {
            "won": int(now[j].sum()),
            "lost": int((now[0] & ~now[j]).sum()),
            "gained": int((~now[0] & now[j]).sum()),
            "ties": int((best[j] < 0).sum()),
            "A": int((best[j] == 32).sum()),
            "U": int((best[j] == 52).sum()),
            "lostA": int(bad[j].sum()),
            "matched60": int((bad[j] & bad[3]).sum()),
            "extra60": int((bad[j] & ~bad[3]).sum()),
            "matchedMean": int((bad[j] & bad[1]).sum()),
            "lead": float(prior.margin(arms[j]).mean()),
        }
    return out


def answers(bad, rows):
    panel = {}
    for j, lang in enumerate(("ko", "en")):
        panel[lang] = dict(
            zip(p.ARMS, bad[j * 5 : j * 5 + 3].any(0).astype(int), strict=True)
        )
    tests = {}
    ok = {}
    for arm, controls in (
        ("mean", ("negative", "rotation", "swap", "only59", "en")),
        ("only60", ("minus60", "orth60", "only59")),
    ):
        for c in controls:
            z = panel["en"]["mean"] if c == "en" else panel["ko"][c]
            tests[arm + "." + c] = test(panel["ko"][arm] - z, 32)
        ok[arm] = all(
            rows[q]["accuracy"]["pass"]
            for q in ([0, 1, 2, 5, 6, 7] if arm == "mean" else [0, 1, 2])
        ) and all(v["pass"] for k, v in tests.items() if k.startswith(arm + "."))
    return {
        "sets": {
            lang: {k: v.reshape(2, 96).sum(1).tolist() for k, v in a.items()}
            for lang, a in panel.items()
        },
        "tests": tests,
        "pass": ok,
    }


def run(root):
    p.bundle.Intervention(root / "pivot-745" / p.bundle.NAME)
    raw, hashes = zip(*(shard(root, j) for j in range(3)), strict=True)
    y = np.stack(raw).transpose(1, 2, 3, 0, 4).reshape(10, 20, 192, 14)
    bad = losses(y)
    draws = r.prior.common.resample_counts(r.stats.old.draws(p))
    rows = []
    for i, (lang, role) in enumerate(p.ROWS):
        z = y[i]
        # Record in thirds of a logit to preserve exact ties in the sign tests.
        gaps = {"A-ref": 3 * z[..., 9] - z[..., 10:13].sum(-1)}
        if role != "Afirst":
            gaps["A-gold"] = z[..., 9] - z[..., 0]
        m = {k: metric(v, draws) for k, v in gaps.items()}
        a = prior.eligible(z[0])
        flags = {
            k: a["pass"] and all(q["flags"][k] for q in m.values())
            for k in m["A-ref"]["flags"]
        }
        rows.append(
            {
                "lang": lang,
                "role": role,
                "accuracy": a,
                "metrics": m,
                "choices": choices(z, bad[i]),
                "pass": flags,
            }
        )
    n = sum(z["tests"] for row in rows for z in row["metrics"].values())
    outcome = answers(bad, rows)
    check(n == 756 and len(outcome["tests"]) == 8, "family")
    return {
        "spec": p.spec(),
        "shards": hashes,
        "artifact": p.bundle.SHA,
        "tests": n,
        "rows": rows,
        "answers": outcome,
    }


if __name__ == "__main__":
    doc = run(p.ROOT)
    r.stats.write(p.ROOT / "pivot-alphashift.json", doc)
    print(doc["answers"]["pass"])
