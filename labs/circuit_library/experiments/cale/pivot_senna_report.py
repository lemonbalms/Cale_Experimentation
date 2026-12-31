"""Audit the frozen ranking and all held-out conditions, including negative results."""

import hashlib
import json
from math import comb

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_cassia_report as prior
from experiments.cale import pivot_mixer as mixer
from experiments.cale import pivot_senna as p
from experiments.cale import pivot_senna_rank as rank
from experiments.cale.causal_stats import check
from experiments.cale.pivot_lovage_report import B_ROW, metrics

PAIRS = {
    "put": ("put", "base"),
    "putOnly": ("put14", "base"),
    "putNeed": ("put", "put23"),
    "drop": ("full", "omit"),
    "dropOnly": ("drop14", "omit"),
    "dropNeed": ("full", "drop23"),
}
SCORES = {k for pair in PAIRS.values() for k in pair} - {"base"}


def evidence(diff):
    check(diff.shape == (96,) and np.isfinite(diff).all(), "paired differences")
    pos, neg = int((diff > 0).sum()), int((diff < 0).sum())
    tail = sum(comb(pos + neg, k) for k in range(pos, pos + neg + 1)) / 2 ** (pos + neg)
    quarters = np.sign(diff).reshape(4, 24).sum(1).astype(int)
    return {
        "positive": pos,
        "negative": neg,
        "ties": 96 - pos - neg,
        "quarters": quarters.tolist(),
        "p": tail,
        "mean": float(diff.mean()),
        "passed": bool(
            tail < 0.025 / p.FAMILY and quarters.min() > 0 and diff.mean() > 0
        ),
    }


def contrast(delta):
    check(delta.shape == (96, 5), "controls")
    tests = [evidence(-delta[:, 0] - abs(d)) for d in [np.zeros(96), *delta.T[1:]]]
    return {
        "means": delta.mean(0).tolist(),
        "tests": tests,
        "passed": all(t["passed"] for t in tests),
    }


def geometry(grams):
    g = np.asarray(grams, dtype=float)
    check(
        g.shape == (3, 5, 5)
        and np.isfinite(g).all()
        and np.allclose(g, g.transpose(0, 2, 1))
        and np.linalg.eigvalsh(g).min() >= -1e-8,
        "gram",
    )
    sizes = np.sqrt(g.diagonal(axis1=1, axis2=2))
    if not (sizes > 0).all():
        return {"matched": False}
    ratios = sizes[:, 1:] / sizes[:, :1]
    cos = np.abs(g[:, 0, 1:3] / (sizes[:, :1] * sizes[:, 1:3]))
    return {
        "min": float(ratios.min()),
        "max": float(ratios.max()),
        "cos": float(cos.max()),
        "matched": bool(
            ratios.min() >= 0.95 and ratios.max() <= 1.05 and cos.max() <= 0.05
        ),
    }


def validate(r, i, j, original):
    check(
        r["restored"] == original
        and set(r["arms"]) == set(p.ARMS)
        and set(r["geometry"]) == {"put", "omit", "full"}
        and all(len(g) == 2 for g in r["geometry"].values())
        and all(set(u) == SCORES for u in r["arms"].values()),
        "arms",
    )
    base = np.asarray(r["baseline"])
    scores = np.asarray(
        [base, *[v for a in r["arms"].values() for v in a.values()]], dtype=float
    )
    check(
        scores.shape == (36, 64, 8)
        and np.isfinite(scores).all()
        and (scores[..., 6] >= scores[..., 7]).all()
        and (scores[..., 4] != scores[..., 5]).all()
        and (scores[..., 4:6] % 1 == 0).all()
        and (scores[..., 4:6] >= 0).all(),
        "ranks",
    )
    target = np.asarray(
        [ord(w[p.position(i)]) - 33 for pair in p.words(i)[j::3] for w in pair]
    )
    rival = np.asarray([ord(c) - 33 for pair in p.rival(i)[j::3] for c in pair])
    frozen = np.where(base[:, 4] == target, base[:, 5], base[:, 4])
    counts = np.asarray(r["second_count"])
    check(
        counts.shape == (64,)
        and (counts >= 1).all()
        and (counts % 1 == 0).all()
        and (counts[base[:, 6] == base[:, 7]] >= 2).all(),
        "multiplicity",
    )
    ids = [target, rival, frozen, np.full(64, 33)]
    for k, idx in enumerate(ids):
        for l in range(k):
            mask = idx == ids[l]
            check(
                np.array_equal(scores[:, mask, k], scores[:, mask, l]),
                "identical token",
            )
        for q in (4, 5):
            same = scores[..., q] == idx
            check(
                np.array_equal(scores[..., k][same], scores[..., q + 2][same]),
                "token score",
            )
        check(
            ((scores[..., 4] == idx) | (scores[..., k] <= scores[..., 7])).all(),
            "ceiling",
        )


def transitions(before, after):
    a = metrics(before)[:, 3].astype(bool)
    b = metrics(after)[:, 3].astype(bool)
    return {
        "wins": int(b.sum()),
        "lost": int((a & ~b).sum()),
        "gained": int((b & ~a).sum()),
        "ties": int((after[:, 6] == after[:, 7]).sum()),
    }


def cell(jobs, i, z, ratios, k):
    rows = [job[i - 12] for job in jobs]
    base = prior.interleave([r["baseline"] for r in rows], z)
    other = prior.interleave([job[(i ^ 1) - 12]["baseline"] for job in jobs], z)
    paired = prior.eligible(metrics(base)) and prior.eligible(metrics(other))
    geo = {
        key: geometry([r["geometry"][key][z] for r in rows])
        for key in ("put", "omit", "full")
    }
    values = {
        s: prior.interleave([[r["arms"][arm][s] for arm in p.ARMS] for r in rows], z)
        for s in SCORES
    }
    gaps = {s: metrics(v)[..., 0] for s, v in values.items()}
    gaps["base"] = metrics(base)[:, :1]
    table = {s: contrast(gaps[b] - gaps[a]) for s, (b, a) in PAIRS.items()}
    full_shift = float((gaps["full"][:, 0] - gaps["base"][:, 0]).mean())
    a = ratios[i, z, :2, k]
    ready = paired and all(g["matched"] for g in geo.values()) and a.min() > 0
    majority = (
        a.min() >= 0.5
        and full_shift < 0
        and all(table[s]["means"][0] <= 0.5 * full_shift for s in ("put", "drop"))
    )
    passed = bool(ready and all(v["passed"] for v in table.values()))
    return {
        "row": i,
        "placement": z,
        "block": 1 + i // 6,
        "code": p.CODES[i // 2 % 3][z],
        "cue": p.CUE[p.position(i)][0],
        "alignment": a.tolist(),
        "full": full_shift,
        "geometry": geo,
        "paired": paired,
        "outcomes": {
            "base": transitions(base, base),
            **{s: transitions(base, v[:, 0]) for s, v in values.items()},
        },
        "contrasts": table,
        "passed": passed,
        "majority": bool(passed and majority),
    }


def audit(root=p.ROOT):
    grid, hashes = rank.read(root)
    folder = root / "pivot-625"
    choice = (folder / "selection.json").read_bytes()
    winner = json.loads(choice)
    verify = rank.selection(grid)
    check(
        winner["prefix"] == hashes
        and winner["spec"] == p.spec()
        and winner["winner"] == verify["winner"]
        and [r[0] for r in winner["ranking"]] == [r[0] for r in verify["ranking"]]
        and np.allclose(
            [r[1] for r in winner["ranking"]],
            [r[1] for r in verify["ranking"]],
            rtol=0,
            atol=1e-12,
        ),
        "selection",
    )
    jobs = []
    traces = []
    for j in range(3):
        raw = (folder / f"trace-{j}.json").read_bytes()
        doc = json.loads(raw)
        traces.append(hashlib.sha256(raw).hexdigest())
        check(
            doc["job"] == j
            and doc["spec"] == p.spec()
            and doc["selection"] == hashlib.sha256(choice).hexdigest()
            and doc["winner"] == winner["winner"]
            and doc["prefix"] == hashes[j]
            and doc["mixer"] == mixer.WEIGHTS
            and doc["vocabulary"] == B_ROW
            and len(doc["rows"]) == 12,
            "trace",
        )
        prefix = json.loads((folder / f"prefix-{j}.json").read_bytes())["rows"]
        for i, r in enumerate(doc["rows"], 12):
            validate(r, i, j, prefix[i]["logits"])
        jobs.append(doc["rows"])
    ratios = rank.ratios(grid)
    k = p.WRITES.index(winner["winner"])
    rows = [cell(jobs, i, z, ratios, k) for i in range(12, 24) for z in (0, 1)]
    check(len(rows) * len(PAIRS) * 5 == p.TAILS, "test count")
    half = (ratios[:, :, 2] >= 0.5).argmax(-1)
    check(np.allclose(ratios[:, :, 2, -1], 1), "last boundary")
    return {
        **winner,
        "trace": traces,
        "first_half": [[p.WRITES[k] for k in line] for line in half],
        "ratios": ratios.tolist(),
        "rows": rows,
        "counts": {
            "/".join(codes): {
                key: sum(int(r[key]) for r in rows if r["code"] in codes)
                for key in ("paired", "passed", "majority")
            }
            for codes in p.CODES
        },
    }


if __name__ == "__main__":
    doc = audit()
    full.atomic(
        p.ROOT / "pivot-senna.json",
        json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
    )
    print(doc["winner"], doc["counts"])
