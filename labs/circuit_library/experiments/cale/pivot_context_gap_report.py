"""Paired background dependence test on two on-model crossed norm inputs."""

import hashlib
import itertools
import json

import numpy as np

from experiments.cale import pivot_arrow_report as arrow
from experiments.cale import pivot_context_gap as p
from experiments.cale import pivot_deposit, pivot_inlet, preflight
from experiments.cale.causal_stats import check


def residual(x, y, z, w):
    # Arrays are ordered by the panel. Both logits use the same left minus right sign.
    return (z + w) - (x + y)


def paired(interactions):
    return (interactions[:, 0] - interactions[:, 1]) / 2


def closure(delta):
    diff = delta[:, 0] - delta[:, 1] - delta[:, 2]
    error = float(abs(diff[::2] - diff[1::2]).max())
    check(error <= 1e-6, "projected corner closure")
    return error


def score(jobs, idx, words, panel, num):
    names = (
        ("native.clean", "native.swap", "core.move", "gate.move")
        if num == 408
        else ("native.clean", "native.swap", "7", "gate")
    )
    items = [j["rows"][idx] for j in jobs]
    columns = [ord(c) - 65 for c in panel]
    errors = []
    for row in items:
        if num == 408:
            parts = [np.asarray(row[k]["change"])[:, 1] for k in ("core", "gate")]
            delta = np.column_stack([np.asarray(row["decomposition"])[:, 1], *parts])
        else:
            delta = np.column_stack([row["delta"][k] for k in names[1:]])
        check(delta.shape == (64, 3) and np.isfinite(delta).all(), "projected changes")
        errors.append(closure(delta))
    a = np.empty((96, 2, 4))
    leads = np.empty((96, 2))
    for i, pair in enumerate(words):
        rec = items[i % 3]["scores"]
        for j, ch in enumerate(panel):
            k = 2 * (i // 3) + int(pair[0][-1] != ch)
            check(pair[k % 2][-1] == ch, "recipient order")
            for u, key in enumerate(names):
                scores = rec[key]
                vals = scores["letters"][k]
                a[i, j, u] = vals[columns[0]] - vals[columns[1]]
                if not u:
                    target = ord(ch if idx % 2 else pair[0][0]) - 65
                    best = int(scores["top"][k][0] == target + 32)
                    leads[i, j] = vals[target] - scores["values"][k][best]
    check(np.isfinite(a).all() and np.isfinite(leads).all(), "scores")
    chunks = leads.reshape(4, 24, 2)
    wins = (chunks > 0).sum(1)
    baseline = bool(
        wins.sum(0).min() >= 80 and wins.min() >= 17 and chunks.mean(1).min() > 0
    )
    interaction = residual(*a.transpose(2, 0, 1))
    result = paired(interaction)
    summary = {
        "eligible": baseline,
        "projection_error": max(errors),
        "left": float(interaction[:, 0].mean()),
        "right": float(-interaction[:, 1].mean()),
        "mean": float(result.mean()),
        "positive": int((result > 0).sum()),
        "negative": int((result < 0).sum()),
    }
    return summary, result


def study(root, num, key, plan, hashes):
    jobs = []
    spec = plan.spec()
    for j in range(3):
        path = f"pivot-{num}/{key}-{j}.json"
        raw = (root / path).read_bytes()
        hashes[path] = hashlib.sha256(raw).hexdigest()
        job = json.loads(raw)
        check(
            job["job"] == j
            and job["spec"] == spec
            and job["prior"] == plan.PRIOR
            and len(job["rows"]) == 24,
            "origin",
        )
        jobs.append(job)
    check(len({j["tokens"] for j in jobs}) == 3, "batch identity")
    rows = {}
    tests = {}
    for g, panel in enumerate(plan.PANELS):
        words = plan.pairs()[g * 96 : g * 96 + 96]
        for w, phrase in enumerate(
            itertools.product(("copy", "report"), ("Reply", "Answer"))
        ):
            cell = ".".join((panel, *phrase))
            (first, x), (last, y) = [
                score(jobs, 8 * g + 2 * w + cue, words, panel, num) for cue in (0, 1)
            ]
            rows[cell] = {"first": first, "last": last}
            for m, value in (("last", y), ("cue", y - x)):
                for tag, sign in (("pos", 1), ("neg", -1)):
                    tests[cell + "." + m + "." + tag] = sign * value
    check(len(tests) == 48, "panel family")
    results = arrow.assess(tests, 256)
    for name, row in rows.items():
        row["tests"] = {
            key[len(name) + 1 :]: v
            for key, v in results.items()
            if key.startswith(name + ".")
        }
        row["pass"] = all(row[q]["eligible"] for q in ("first", "last")) and all(
            row["tests"][q + ".pos"]["pass"] for q in ("last", "cue")
        )
    return rows


def main(root=pivot_deposit.ROOT):
    spec = p.spec()
    check(
        preflight.read(root / "pivot-context-gap-inputs.json") == spec,
        "locked contrast",
    )
    hashes = {}
    a = study(root, 408, "inlet", pivot_inlet, hashes)
    b = study(root, 409, "deposit", pivot_deposit, hashes)
    return {"spec": spec, "hashes": hashes, "count": 96, "discovery": a, "held_out": b}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
