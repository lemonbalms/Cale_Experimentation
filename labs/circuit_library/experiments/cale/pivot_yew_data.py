"""Bind all readouts, movement checks and additivity to the registered prompts."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_pine_data as prev
from experiments.cale import pivot_yew as p
from experiments.cale.causal_stats import check

TOKENS = [
    "d6dd7dd859959739a0424b5a227041e1b9919e9c1a9e871693560227aee2c6f2",
    "6ff49db3b59bdcfd678ea9d33e56062c76ed858f3c0ca3bcedce8516a43bef95",
    "fc6751601497e3bcf1bf198108c4e579eab1a5a2486b40229b56792c3f69b169",
]
FROZEN = {
    "axis": "e762bbb4a0f3cb15eda8f9a3896cc0ec4a222c2d432c361f0dc0da6fac7fcb4a",
    "matrices": {
        "gate_proj": "df21d75bb74423a332c8a011a270dce7075f0d462b691320a354800ed6a46981",
        "up_proj": "e72fad78c9f143e633d484abad795c1237ce4cc6b01409946fee405d10217e45",
        "down_proj": "e83980a74a09303c867b2dd78d369898ee3fea67d1f07f2de3e71b8f1cf583a8",
        "shared_expert_gate": "d9b09703991668a09b3fb1fac07e27d52bd8f8aa21219853024ca9d2f32a8915",
    },
}
numbers = prev.numbers
rotate = prev.D.r
margin = prev.margin


def read(jobs, i, *path):
    return prev.base.read(jobs, i, *path, plan=p)


def addition(origin, group):
    check(tuple(group) == (*p.BRANCHES, "add"), "four scores")
    a, b, _, c = [numbers(x, (64, 9)) for x in group.values()]
    # top-2 of a sum need not be in either top-2. Recheck all five logged rows.
    check(
        np.array_equal(
            c[:, :5],
            (a[:, :5].astype(np.float32) + b[:, :5].astype(np.float32))
            - origin[:, :5].astype(np.float32),
        ),
        "sum of changes",
    )


def validate(row, i):
    check(
        set(row) == {"restored", "axis", "matrices", "native", "scores", "probes"}
        and all(row[k] == v for k, v in FROZEN.items())
        and tuple(row["scores"]) == p.ARMS
        and tuple(row["probes"]) == p.DOSES,
        "fixed frame",
    )
    for v in row["scores"].values():
        rotate.base.r.screen.validate(v)
    origin = numbers(row["native"], (64, 9))
    for panel in row["probes"].values():
        check(
            set(panel) == {"gram", "step", "paths", "mixers"}
            and tuple(panel["paths"]) == p.BRANCHES
            and tuple(panel["mixers"]) == p.MIXERS,
            "conditions",
        )
        gram = rotate.validate_gram(panel["gram"], (64,))
        step, error, actual = numbers(panel["step"], (64, 3)).T
        size = np.sqrt(gram[:, 0, 0])
        check(
            np.array_equal(step[::2], -step[1::2])
            and (error >= 0).all()
            and (np.abs(actual - step) <= error + 1e-8).all()
            and (np.abs(size - abs(step)) <= error + 1e-8).all()
            and (abs(actual) <= size + 1e-8).all(),
            "movement",
        )
        for branch in panel["paths"].values():
            check(
                set(branch) == {"gram", "input_null", "output_null"}
                and all(
                    tuple(branch[k]) == p.SENSES for k in ("input_null", "output_null")
                ),
                "rotation inventory",
            )
            rotate.validate_gram(branch["gram"], (64,))
        for v in panel["mixers"].values():
            addition(origin, v)


def load(root=p.ROOT):
    jobs, meta = prev.base.prior.intake.load(root, p, "yew", 481, validate)
    check(meta["tokens"] == TOKENS, "independent tokenization")
    ref = root / "pivot-larch.json"
    digest = hashlib.sha256(ref.read_bytes()).hexdigest()
    check(digest == p.old.old.old.old.REFERENCE, "38 reference")
    weights = json.loads(ref.read_bytes())["weights"]
    for j, job in enumerate(jobs):
        for i, row in enumerate(job):
            check(row["restored"] == weights, "38 weights")
            start = 96 * (i // 8)
            words = [w for pair in p.pairs()[start + j : start + 96 : 3] for w in pair]
            first = np.array([ord(w[0]) - 33 for w in words])
            prev.verify_endpoint(row["native"], row["scores"][p.NATIVE], first)
            target = np.array([36 if w.endswith("C") else -36 for w in words])
            check(
                np.array_equal(
                    np.asarray(row["probes"]["fixed"]["step"])[:, 0], target
                ),
                "single endpoint sign",
            )
            scores = [row["native"]]
            for v in row["probes"].values():
                for branch in v["paths"].values():
                    for k in ("input_null", "output_null"):
                        scores.extend(branch[k].values())
                for group in v["mixers"].values():
                    scores.extend(group.values())
            prev.check_scores(scores, first)
    meta["hashes"][ref.name] = digest
    return jobs, {**meta, **FROZEN, "spec": p.spec()}


def context(jobs, i, dose):
    root = ("probes", dose)
    start = read(jobs, i, "native")
    first = [ord(x[0]) - 33 for x, _ in p.pairs()[i // 8 * 96 : i // 8 * 96 + 96]]
    answer = np.broadcast_to([32, 34] if i % 2 else np.array(first)[:, None], (96, 2))
    baseline = prev.eligibility({"lead": margin(start, answer)})
    raw = read(jobs, i, *root, "step")
    lengths = np.linalg.norm(raw.reshape(32, 3, 2, 3), axis=0)
    ratio = np.divide(
        lengths[..., 1], lengths[..., 0], out=np.ones((3, 2)), where=lengths[..., 0] > 0
    )

    def controls(*path):
        return rotate.turns(read(jobs, i, *root, *path, "gram"))["group"]

    report = {
        "baseline": baseline,
        "error": float(ratio.max()),
        "input": controls(),
        "output": {k: controls("paths", k) for k in p.BRANCHES},
    }
    report["valid"] = {
        k: bool(
            baseline["eligible"]
            and ratio.max() <= 0.05
            and report["input"]["matched"]
            and report["output"][k]["matched"]
        )
        for k in p.BRANCHES
    }
    return start, answer, raw[..., 0], report
