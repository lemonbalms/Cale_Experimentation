"""Build a fully local browser view of all measured 210/211 four-way scores."""

import base64
import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import span_data as d
from experiments.cale import span_joint as joint
from experiments.cale import span_plan as p
from experiments.cale.causal_stats import check


def pack(scores):
    words = np.ascontiguousarray(scores, dtype="<f4").view("<u4")
    top = (words >> 16).astype("<u2")
    check(np.array_equal((top.astype("<u4") << 16).view("<f4"), scores), "score loss")
    return base64.b64encode(top.tobytes()).decode("ascii")


def panel(seed, root):
    rows, scores, audits = d.half(root, seed)
    return {
        "seed": seed,
        "rows": [
            [r["id"], r["list"], r["letters"], r["options"], r["slot"], r["cue"]]
            for r in rows
        ],
        "sources": [r["trial"] for r in audits],
        "scores": pack(scores.transpose(1, 0, 2)),
    }


def build(root=p.ROOT):
    gate = d.gate(root)
    audit = preflight.read(root / "span-audit.json")
    matched = preflight.read(root / "span-joint.json")
    reciprocal = preflight.read(root / "span-reciprocal.json")
    contrasts = {"210": reciprocal["discovery"], "211": reciprocal["test"]}
    check(
        audit["baseline"] == lab_plan.digest(gate)
        and audit["preregistration"] == lab_plan.digest(p.RULES),
        "study drift",
    )
    check(
        preflight.read(root / "span-joint-plan.json") == joint.PROTOCOL,
        "table protocol",
    )
    groups = {name.split("-")[1]: panel(s, root) for s, name in p.SEEDS.items()}
    for key, study in audit["studies"].items():
        refs = study["files"]
        check(
            [r["trial"] for r in refs]
            == groups[key + "a"]["sources"] + groups[key + "b"]["sources"],
            "trial change",
        )
        check(
            lab_plan.digest([refs[:3], refs[3:]]) == matched[key]["sources"],
            "table drift",
        )
        check(contrasts[key]["sources"] == matched[key]["sources"], "pair drift")
    data = {
        "groups": groups,
        "positions": p.SITES,
        "keys": p.KEYS,
        "cube": joint.CUBE,
        "gates": audit["replicated"],
        "reciprocal": contrasts,
        "primary": {k: v["panels"]["1-AB"] for k, v in matched.items()},
    }
    template = (root / "span_view.html.in").read_text()
    check(template.count("{{DATA}}") == 1, "missing placeholder")
    return template.replace(
        "{{DATA}}",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
