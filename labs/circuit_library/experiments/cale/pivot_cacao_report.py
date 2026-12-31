"""Count paired sign changes from replacing only the last dot product."""

import hashlib
import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_cacao as p
from experiments.cale import pivot_senna_report as prior
from experiments.cale.causal_stats import check

TOKENS = (
    "d28813d980d7cf8d1e17c7d1521308ec9f4393c8bb06296daca826b7373df447",
    "82e175f86356e9283d3c45e86315cb4d87f81a459552dbf2590ef2ef14f47996",
    "42edbfba8665252743b3f1b6e3d553d6011e29e26e88cbcba556b402a2f7776a",
)
PAIRS = {
    "direct": ("direct", "base"),
    "only": ("only", "base"),
    "need": ("direct", "restored"),
}


def differences(delta):
    check(delta.shape == (96, 5, 2) and np.isfinite(delta).all(), "two scores")
    target = -delta[:, 0:1, :]
    return target - np.concatenate(
        [np.zeros_like(target), np.abs(delta[:, 1:])], axis=1
    )


def compare(delta):
    outcomes = differences(delta)
    result = {}
    for i, key in enumerate(("native", "fp64")):
        tests = [prior.evidence(row) for row in outcomes[:, :, i].T]
        for t in tests:
            t["passed"] = t["passed"] and t["p"] < 0.025 / p.FAMILY
        result[key] = {
            "tests": tests,
            "means": delta[:, :, i].mean(0).tolist(),
            "passed": all(t["passed"] for t in tests),
        }
    # First index is the native sign. Row and column order is negative, tie, positive.
    result["sign_changes"] = [
        np.bincount(
            3 * (np.sign(x[:, 0]).astype(int) + 1) + np.sign(x[:, 1]).astype(int) + 1,
            minlength=9,
        )
        .reshape(3, 3)
        .tolist()
        for x in outcomes.transpose(1, 0, 2)
    ]
    return result


def aggregate(jobs, i, z):
    rows = [j[i] for j in jobs]
    fetch = prior.prior.interleave
    base = fetch([r["baseline"] for r in rows], z)
    alt = fetch([j[i ^ 1]["baseline"] for j in jobs], z)
    eligible = all(prior.prior.eligible(prior.metrics(y)) for y in (base, alt))
    geo = prior.geometry([r["geometry"][z] for r in rows])
    values = {
        k: fetch([[r["arms"][a][k] for a in p.ARMS] for r in rows], z)
        for k in ("only", "direct", "restored")
    }
    values["base"] = fetch([r["base"] for r in rows], z)[:, None, :]
    check(np.array_equal(values["base"][:, 0, :2], base[:, :2]), "baseline")
    gaps = {k: x[..., ::2] - x[..., 1::2] for k, x in values.items()}
    contrasts = {k: compare(gaps[a] - gaps[b]) for k, (a, b) in PAIRS.items()}
    return {
        "block": i // 2 + 1,
        "code": p.CODES[0][z],
        "cue": p.CUE[p.position(i)][0],
        "geometry": geo,
        "paired": eligible,
        "contrasts": contrasts,
        "primary": {
            m: eligible and geo["matched"] and contrasts["only"][m]["passed"]
            for m in ("native", "fp64")
        },
    }


def load(root):
    before = json.loads((root / "pivot-rooibos.json").read_bytes())
    chosen = json.loads((root / "pivot-625/selection.json").read_bytes())
    check(
        p.spec() == json.loads((root / "pivot-cacao-inputs.json").read_bytes())
        and chosen["spec"] == p.old.spec()
        and before["spec"] == p.old.old.spec(),
        "plan",
    )
    hashes = []
    jobs = []
    for j in range(3):
        ref = (root / f"pivot-625/prefix-{j}.json").read_bytes()
        check(hashlib.sha256(ref).hexdigest() == chosen["prefix"][j], "prior")
        raw = (root / f"pivot-627/precision-{j}.json").read_bytes()
        hashes.append(hashlib.sha256(raw).hexdigest())
        doc = json.loads(raw)
        check(
            doc["spec"] == p.spec()
            and doc["job"] == j
            and doc["tokens"] == TOKENS[j]
            and doc["weights"] == json.loads(ref)["weights"]
            and doc["vocabulary"] == prior.B_ROW
            and doc["head"] == before["edits"]["h22"]["sha"]
            and doc["axis"] == p.AXIS,
            "model",
        )
        check(
            doc["permutation_layers"] == len(doc["fold"]) == 40
            and doc["undo_layers"] == 1
            and len(doc["rows"]) == 4
            and all(
                a == 8
                and 0 <= c <= 8
                and (134 if i % 24 < 4 else 8) - 64 * c
                <= b
                <= (134 if i % 24 < 4 else 8)
                for i, (a, b, c) in enumerate(doc["fold"])
            ),
            "coverage",
        )
        for i, r in enumerate(doc["rows"]):
            check(
                set(r["arms"]) == set(p.ARMS)
                and all(
                    set(x) == {"only", "direct", "restored"} for x in r["arms"].values()
                )
                and len(r["geometry"]) == 2,
                "arms",
            )
            arr = np.array(
                [r["base"], *[v for x in r["arms"].values() for v in x.values()]]
            )
            base = np.asarray(r["baseline"])
            check(
                arr.shape == (16, 64, 4)
                and np.isfinite(arr).all()
                and base.shape == (64, 8)
                and np.isfinite(base).all()
                and (base[:, 6] >= base[:, 7]).all()
                and (base[:, 4] != base[:, 5]).all(),
                "scores",
            )
            ids = np.array(
                [
                    [ord(w[p.position(i)]) - 33, ord(w[p.position(i ^ 1)]) - 33]
                    for pair in p.words(i)[j::3]
                    for w in pair
                ]
            )
            check(
                np.array_equal(
                    base[:, 3], np.where(ids[:, 0] == 33, base[:, 0], base[:, 1])
                ),
                "B score",
            )
            for k in (0, 1):
                mask = ids[:, k] == base[:, 4]
                check(
                    (base[~mask, k] <= base[~mask, 7]).all()
                    and np.array_equal(base[mask, k], base[mask, 6]),
                    "native ranks",
                )
        jobs.append(doc["rows"])
    return jobs, hashes


def audit(root=p.ROOT):
    jobs, hashes = load(root)
    rows = [aggregate(jobs, i, z) for i in range(4) for z in range(2)]
    primary = [r["primary"] for r in rows if r["cue"] == "last" and r["code"] == "XB"]
    check(len(primary) == 2 and len(rows) * len(PAIRS) * 5 * 2 == p.TAILS, "tests")
    return {
        "rows": rows,
        "spec": p.spec(),
        "hashes": hashes,
        "primary": primary,
        "replicated": all(v["native"] for v in primary),
        "sensitive": all(v["native"] != v["fp64"] for v in primary),
    }


if __name__ == "__main__":
    doc = audit()
    full.atomic(
        p.ROOT / "pivot-cacao.json",
        json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
    )
    print(doc["primary"])
