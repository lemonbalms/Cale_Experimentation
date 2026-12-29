"""Offline four-context comparison. Every displayed score is an exact BF16 value."""

import base64
import json

import numpy as np

from experiments.cale import lab_plan, match_data, match_figure, match_plan, preflight
from experiments.cale import write24_context as context
from experiments.cale import write24_plan as p
from experiments.cale import write24_report as primary
from experiments.cale.causal_stats import check


def encode(x):
    scores = np.stack(
        [
            x[primary.key(v, f"m{i}")].reshape(-1, 4)
            for v in match_plan.LAYOUTS
            for i in range(8)
        ],
        axis=1,
    )
    high = (scores.astype("<f4").view("<u4") >> 16).astype("<u2")
    check(
        np.isfinite(scores).all()
        and np.array_equal((high.astype("<u4") << 16).view("<f4"), scores),
        "cannot encode as BF16",
    )
    return base64.b64encode(high.tobytes()).decode("ascii")


def build():
    root = match_plan.ROOT
    result = preflight.read(root / "write24-audit.json")
    checks = preflight.read(root / "write24-context.json")
    check(checks == context.build(), "context audit mismatch")
    data = {"layouts": list(match_plan.LAYOUTS), "groups": {}}
    native = preflight.read(root / "match-native.json")
    for g in match_plan.COHORTS:
        previous, _, records = match_data.gather(g, p.MODE, native[g])
        x, refs = primary.gather(g, previous, records, result["audit"])
        check(refs == result["groups"][g]["sources"], "changed scores")
        data["groups"][g] = {"rows": match_figure.rows(g), "scores": encode(x)}
    data["audit"] = lab_plan.digest(checks)
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    template = (root / "write24_view.html.in").read_text()
    check(template.count("{{DATA}}") == 1, "viewer template")
    return template.replace("{{DATA}}", raw)


if __name__ == "__main__":
    print(build(), end="")
