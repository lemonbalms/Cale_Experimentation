"""Package verified aggregate tables for a self-contained residual explorer."""

import hashlib
import json

from experiments.cale import pivot_pine as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = json.loads((root / "pivot-pine.json").read_bytes())
    check(report["spec"] == p.spec() and report["count"] == 63360, "manifest")
    for key, digest in report["hashes"].items():
        check(
            hashlib.sha256((root / key).read_bytes()).hexdigest() == digest, "evidence"
        )
    report["valid"] = {}
    for ref, frame in report["frames"].items():
        panel, _, _, cue, dose, end = ref.split(".")
        key = f"{panel}.{dose}.{end}.{cue}"
        flags = report["valid"].setdefault(key, {})
        for arm, entry in frame["comparisons"].items():
            flags[arm] = flags.get(arm, 0) + int(entry["margin"]["valid"])
    check(len(report["valid"]) == 18, "coverage")
    template = (root / "pivot-pine.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "single slot")
    return template.replace(
        "@@DATA@@",
        json.dumps(
            {
                k: report[k]
                for k in (
                    "valid",
                    "behavior",
                    "intervals",
                    "passed",
                    "recurrent",
                )
            },
            separators=(",", ":"),
            allow_nan=False,
        ).replace("<", r"\u003c"),
    )


if __name__ == "__main__":
    print(build(), end="")
