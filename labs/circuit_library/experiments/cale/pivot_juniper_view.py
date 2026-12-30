"""Render an offline split-screen and order explorer with verified inputs."""

import hashlib
import json

from experiments.cale import pivot_juniper as p
from experiments.cale.causal_stats import check


def compact(report):
    frames = {}
    for name, frame in report["frames"].items():
        frames[name] = {
            k: {"estimates": v["estimates"], "valid": v["valid"]}
            for k, v in frame["arms"].items()
        }
    return {
        "frames": frames,
        "sets": report["selection"]["sets"],
        "joint": report["joint"],
        "posthoc": report["posthoc"],
        "passed": report["passed"],
        "order": report["order"]["frames"],
    }


def render(report, template):
    check(template.count("@@DATA@@") == 1, "single data slot")
    return template.replace(
        "@@DATA@@",
        json.dumps(compact(report), allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


def build(root=p.ROOT):
    report = json.loads((root / "pivot-juniper.json").read_bytes())
    check(report["spec"] == p.spec(), "plan identity")
    for path, h in report["hashes"].items():
        check(
            hashlib.sha256((root / path).read_bytes()).hexdigest() == h, "source hash"
        )
    return render(report, (root / "pivot-juniper.html.in").read_text())


if __name__ == "__main__":
    print(build(), end="")
