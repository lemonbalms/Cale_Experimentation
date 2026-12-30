"""Package verified aggregate tables for a self-contained crossover explorer."""

import hashlib
import json

from experiments.cale import pivot_fir as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = json.loads((root / "pivot-fir.json").read_bytes())
    check(report["spec"] == p.spec() and report["count"] == 78432, "manifest")
    for key, digest in report["hashes"].items():
        check(
            hashlib.sha256((root / key).read_bytes()).hexdigest() == digest, "evidence"
        )
    template = (root / "pivot-fir.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "single slot")
    return template.replace(
        "@@DATA@@",
        json.dumps(
            {
                k: report[k]
                for k in (
                    "opportunity",
                    "behavior",
                    "intervals",
                    "passed",
                    "replicated_repairs",
                )
            },
            separators=(",", ":"),
            allow_nan=False,
        ).replace("<", r"\u003c"),
    )


if __name__ == "__main__":
    print(build(), end="")
