"""Audit all precommitted bridge cells before aggregating by independent letter set."""

import hashlib
import json
import re

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_chicory as p
from experiments.cale import pivot_senna_report as prev
from experiments.cale.causal_stats import check

TOKENS = (
    "c289405a976ee2e2961b1ec6356de55b5d7b6a1be4315ca68e43952051684ed5",
    "cbffe9a01ce7c3e6cf597d33f7704cf3a1641edc5ce6e3a9ab884614b4141b26",
    "4fe1bac745a98729e8ec9b04ad43c391efba697165c6c11305d34061f33c3992",
)
KINDS = ("source", "put", "hold", "cue")
GEOM = {"induce": "put", "restore": "hold", "cue": "cue"}


def validate(row, i, j):
    check(
        row["checked"] == len(p.NAMES)
        and re.fullmatch("[a-f0-9]{64}", row["restored"])
        and set(row["geometry"]) == set(KINDS)
        and all(len(v) == 2 for v in row["geometry"].values())
        and all(set(row[r]) == set(p.NAMES) for r in (*p.READS, "alpha"))
        and row["live"]["native"] == row["axis"]["native"],
        "design coverage",
    )
    a = np.array([row["alpha"][k] for k in p.NAMES])
    check(
        a.shape == (len(p.NAMES), 64) and np.isfinite(a).all() and not a[0].any(),
        "axis",
    )
    q = np.array([row["coupling"][str(k)] for k in p.HEADS])
    check(
        q.shape == (3, 64, 3)
        and np.isfinite(q).all()
        and (q[:, :, :2] >= 0).all()
        and (q[:, :, 2] ** 2 <= q[:, :, 0] * q[:, :, 1] + 1e-12).all(),
        "coupling",
    )
    for z in range(2):
        for kind, index in (("put", 0), ("hold", 0), ("cue", 1)):
            check(
                np.isclose(
                    row["geometry"][kind][z][0][0],
                    q[1, z::2, index].sum(),
                    rtol=1e-10,
                    atol=1e-12,
                ),
                "mediator energy",
            )
    y = np.array([row[r][k] for r in p.READS for k in p.NAMES])
    check(
        y.shape == (2 * len(p.NAMES), 64, 8)
        and np.isfinite(y).all()
        and (y[:, :, 4] >= y[:, :, 5]).all()
        and (y[:, :, 2] != y[:, :, 3]).all()
        and (y[:, :, 2:4] >= 0).all()
        and (y[:, :, 2:4] % 1 == 0).all(),
        "top two",
    )
    ids = [
        [ord(w[p.position(i)]) - 33 for pair in p.words(i)[j::3] for w in pair],
        [ord(c) - 33 for pair in p.rival(i)[j::3] for c in pair],
    ]
    for k, v in enumerate(ids):
        bound = np.where(y[:, :, 2] == v, y[:, :, 4], y[:, :, 5])
        listed = (y[:, :, 2] == v) | (y[:, :, 3] == v)
        check(
            (y[:, :, k] <= bound).all() and (y[:, :, k][listed] == bound[listed]).all(),
            "endpoint",
        )


def load(root):
    old = json.loads((root / "pivot-cacao.json").read_bytes())
    check(
        old["spec"] == p.old.spec()
        and json.loads((root / "pivot-chicory-inputs.json").read_bytes()) == p.spec(),
        "plans",
    )
    hashes = {}
    jobs = []
    for j in range(3):
        ref = (root / f"pivot-627/precision-{j}.json").read_bytes()
        check(hashlib.sha256(ref).hexdigest() == old["hashes"][j], "prior")
        ref = json.loads(ref)
        files = []
        for key in ("prefix", "trace"):
            name = f"pivot-628/{key}-{j}.json"
            raw = (root / name).read_bytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            data = json.loads(raw)
            check(
                data["job"] == j
                and data["spec"] == p.spec()
                and len(data["rows"]) == p.CELLS,
                "worker",
            )
            files.append(data)
        pre, trace = files
        check(
            pre["tokens"] == TOKENS[j]
            and pre["axis"] == p.AXIS
            and all(pre[k] == ref[k] for k in ("weights", "source", "prior", "axis"))
            and len(set(pre["rows"])) == p.CELLS
            and all(re.fullmatch("[a-f0-9]{64}", h) for h in pre["rows"])
            and len(pre["fold"]) == pre["permutation_layers"] == 36
            and pre["undo_layers"] == 0
            and all(
                a == 48 and 0 <= c <= 48 and 174 - 64 * c <= b <= 174
                for a, b, c in pre["fold"]
            ),
            "prefix",
        )
        check(
            trace["prefix"] == hashes[f"pivot-628/prefix-{j}.json"]
            and trace["weights"]
            == {k: v for k, v in pre["weights"].items() if k != "source38"}
            and trace["projection"] == ref["head"]
            and trace["vocabulary"] == prev.B_ROW
            and trace["mixer"] == prev.mixer.WEIGHTS
            and trace["permutation_layers"] == trace["undo_layers"] == 4,
            "replay",
        )
        for i, row in enumerate(trace["rows"]):
            validate(row, i, j)
        jobs.append(trace["rows"])
    return jobs, hashes


def geometry(grams):
    g = np.array(grams, dtype=float)
    check(
        g.shape == (3, 3, 3)
        and np.isfinite(g).all()
        and np.allclose(g, g.transpose(0, 2, 1))
        and np.linalg.eigvalsh(g).min() >= -1e-8,
        "rotation Gram",
    )
    s = g.diagonal(axis1=1, axis2=2)
    if not (s > 0).all():
        return {"matched": False}
    ratio = np.sqrt(s[:, 1:] / s[:, :1])
    cos = np.abs(g[:, 0, 1:] / np.sqrt(s[:, 1:] * s[:, :1]))
    return {
        "min": float(ratio.min()),
        "max": float(ratio.max()),
        "cos": float(cos.max()),
        "matched": bool(
            ratio.min() >= 0.95 and ratio.max() <= 1.05 and cos.max() <= 0.05
        ),
    }


def metrics(y):
    margin = y[:, 0] - np.where(y[:, 0] == y[:, 4], y[:, 5], y[:, 4])
    return np.column_stack((y[:, 0], y[:, 0] - y[:, 1], margin, margin > 0))


def transitions(before, after):
    a = metrics(before)[:, 3] > 0
    b = metrics(after)[:, 3] > 0
    return {
        "wins": int(b.sum()),
        "lost": int((a & ~b).sum()),
        "gained": int((b & ~a).sum()),
        "ties": int((after[:, 4] == after[:, 5]).sum()),
    }


def controls(g, k):
    for arm in p.TESTS[k]:
        if k == "restore":
            yield g["swap"] - g[arm]
        elif k in ("carryNeed", "relayNeed"):
            alternative = "relay" if k == "carryNeed" else "carry"
            yield g[arm] - g[alternative + ("R" if arm == "right" else "L")]
        else:
            yield g[arm] - g["native"]


def signed(d, ctrl, sign, ok):
    tests = [prev.evidence(sign * d - np.abs(c)) for c in [0, *ctrl]]
    for t in tests:
        t["passed"] = (
            t["mean"] > 0 and min(t["quarters"]) > 0 and t["p"] < 0.025 / p.FAMILY
        )
    return {"tests": tests, "passed": ok and all(t["passed"] for t in tests)}


def decide(g, geo, eligible):
    diff = {k: g[x] - g[y] for k, (x, y) in p.PAIR.items()}
    rows = {}
    for k, d in diff.items():
        ctrl = list(controls(g, k))
        ok = eligible and geo[GEOM.get(k, "source")]["matched"]
        rows[k] = {
            "mean": float(d.mean()),
            "controls": [float(c.mean()) for c in ctrl],
            "negative": signed(d, ctrl, -1, ok),
            "positive": signed(d, ctrl, 1, ok),
        }
    passed = {k: v["negative"]["passed"] for k, v in rows.items()}

    def dominant(k):
        return passed["total"] and all(
            passed[t] and rows[t]["mean"] <= 0.5 * rows["total"]["mean"]
            for t in (k, k + "Need")
        )

    remaining = g["hold22"] - g["native"]
    closer = bool(abs(remaining.mean()) < abs(diff["total"].mean()))
    verdict = {
        "bridge": closer
        and all(passed[k] for k in ("total", "induce", "restore", "cue")),
        "carry": dominant("carry"),
        "relay": dominant("relay"),
    }
    diff.update(
        interaction=diff["total"] - diff["carry"] - diff["relay"], remaining=remaining
    )
    return {
        "contrasts": rows,
        "verdict": verdict,
        "closer": closer,
        "remaining": float(remaining.mean()),
        "interaction": float(diff["interaction"].mean()),
    }, diff


def alignment(q):
    a, b, c = q.sum(0)
    return {
        "projection": float(c / b) if b else None,
        "energy": float(a / b) if b else None,
        "cos": float(c / np.sqrt(a * b)) if a * b else None,
        "zero": int((q[:, 0] == 0).sum()),
        "positive": int((q[:, 2] > 0).sum()),
        "negative": int((q[:, 2] < 0).sum()),
    }


def cell(jobs, i, z):
    def grid(key, arm, index=i):
        return prev.prior.interleave([job[index][key][arm] for job in jobs], z)

    base = grid("live", "native")
    eligible = all(
        prev.prior.eligible(metrics(grid("live", "native", j))) for j in (i, i ^ 1)
    )
    block, context, word, _ = p.indices(i)
    geo = {k: geometry([job[i]["geometry"][k][z] for job in jobs]) for k in KINDS}
    obs = {str(k): grid("coupling", str(k)) for k in p.HEADS}
    row = {
        "row": i,
        "placement": z,
        "block": block + 1,
        "context": context,
        "word": ("state", "print")[word],
        "code": p.CODES[context][z],
        "cue": p.CUE[p.position(i)][0],
        "eligible": eligible,
        "geometry": geo,
        "alignment": {k: alignment(q) for k, q in obs.items()},
    }
    vectors = {}
    for r in p.READS:
        scores = {k: grid(r, k) for k in p.NAMES}
        row[r] = {"events": {k: transitions(base, v) for k, v in scores.items()}}
        for method, c in (("native", 0), ("fp64", 6)):
            gaps = {k: a[:, c] - a[:, c + 1] for k, a in scores.items()}
            row[r][method], delta = decide(gaps, geo, eligible)
            vectors.update({f"{r}.{method}.{k}": d for k, d in delta.items()})
    return row, vectors, obs


def interval(w, v):
    draws = w @ v
    bounds = np.quantile(draws, [0.025, 0.975], axis=0)
    return np.stack([bounds[0], v.mean(0), bounds[1]], axis=-1)


def weights():
    rng = np.random.default_rng(p.SEED)
    return (
        np.hstack(
            [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(2)]
        )
        / 192
    )


def pooled(pairs, w):
    # A stem has two questions, two wordings and two placements in this context.
    check(
        len(pairs) == 16 and [x[0]["block"] for x in pairs] == [1] * 8 + [2] * 8,
        "paired panels",
    )

    def pool(k, key):
        return np.concatenate(
            [np.mean([x[k][key] for x in panel], 0) for panel in (pairs[:8], pairs[8:])]
        )

    names = list(pairs[0][1])
    v = np.stack([pool(1, k) for k in names], axis=1)
    aggregate = {}
    for k, ci, d in zip(names, interval(w, v), v.T, strict=True):
        aggregate[k] = {
            "ci": ci.tolist(),
            "positive": int((d > 0).sum()),
            "negative": int((d < 0).sum()),
            "ties": int((d == 0).sum()),
        }
    align = {}
    for head in p.HEADS:
        h = str(head)
        q = pool(2, h)
        a, b, c = (w @ q).T
        detail = alignment(q)
        for metric, num, den in [
            ("projection", c, b),
            ("energy", a, b),
            ("cos", c, np.sqrt(a * b)),
        ]:
            detail[metric + "Bounds"] = (
                np.quantile(num / den, [0.025, 0.975]).tolist()
                if (den > 0).all()
                else None
            )
        align[h] = detail
    counts = {}
    for r in p.READS:
        counts[r] = {}
        for method in ("native", "fp64"):
            cells = [x[0][r][method] for x in pairs]
            counts[r][method] = {
                s: {
                    k: sum(y["contrasts"][k][s]["passed"] for y in cells)
                    for k in p.PAIR
                }
                for s in ("negative", "positive")
            }
            counts[r][method]["verdict"] = {
                k: sum(y["verdict"][k] for y in cells)
                for k in ("bridge", "carry", "relay")
            }
    return {"effects": aggregate, "alignment": align, "counts": counts}


def audit(root=p.ROOT):
    jobs, hashes = load(root)
    data = [cell(jobs, i, z) for i in range(p.CELLS) for z in (0, 1)]
    w = weights()
    summary = [pooled([v for v in data if v[0]["context"] == c], w) for c in range(3)]
    verdict = {
        k: all(summary[0]["counts"][r]["native"]["verdict"][k] == 16 for r in p.READS)
        for k in ("bridge", "carry", "relay")
    }
    rows = [v[0] for v in data]
    check(
        sum(
            len(c[s]["tests"])
            for row in rows
            for r in p.READS
            for m in ("native", "fp64")
            for c in row[r][m]["contrasts"].values()
            for s in ("negative", "positive")
        )
        == p.TAILS,
        "tails",
    )
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "rows": rows,
        "summary": summary,
        "verdict": verdict,
    }


def stable(v):
    if isinstance(v, float):
        return float(format(v, ".11g"))
    if isinstance(v, list):
        return [stable(x) for x in v]
    if isinstance(v, dict):
        return {k: stable(x) for k, x in v.items()}
    return v


if __name__ == "__main__":
    doc = stable(audit())
    full.atomic(
        p.ROOT / "pivot-chicory.json",
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n",
    )
    print(doc["verdict"], flush=True)
    for r in p.READS:
        print(r, doc["summary"][0]["counts"][r]["native"], flush=True)
