"""Package only aggregate readouts for the self-contained held-out explorer."""

import hashlib
import json

from experiments.cale import pivot_yew as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = json.loads((root / "pivot-yew.json").read_bytes())
    check(report["spec"] == p.spec() and report["count"] == 13824, "manifest")
    for key, digest in report["hashes"].items():
        check(
            hashlib.sha256((root / key).read_bytes()).hexdigest() == digest, "evidence"
        )
    view = {
        k: report[k]
        for k in ("intervals", "matched", "behavior", "passed", "recurrent", "repeated")
    }
    view["quality"] = {}
    for label, item in report["geometry"].items():
        panel, _, _, cue, dose = label.split(".")
        key = f"{panel}.{dose}.{cue}"
        view["quality"].setdefault(key, []).append(
            [item["error"], all(item["valid"].values())]
        )
    check(
        len(view["behavior"]) == 24
        and len(view["quality"]) == 12
        and all(len(x) == 4 for x in view["quality"].values()),
        "panels",
    )
    template = (root / "pivot-yew.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "slot")
    return template.replace(
        "@@DATA@@",
        json.dumps(view, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
