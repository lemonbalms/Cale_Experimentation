"""Embed the measured interventions as an offline readout explorer."""

import hashlib
import json

from experiments.cale import pivot_crossbar as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = preflight.read(root / "pivot-crossbar.json")
    check(
        report["spec"] == p.spec() and report["hashes"]["pivot-mixer.json"] == p.PRIOR,
        "manifest",
    )
    for path, expected in report["hashes"].items():
        check(
            path == "pivot-mixer.json"
            or path
            in {
                f"pivot-{n}/{k}-{j}.json"
                for n, k in ((395, "mixer"), (396, "crossbar"))
                for j in range(3)
            },
            "report source",
        )
        check(
            hashlib.sha256((root / path).read_bytes()).hexdigest() == expected,
            "input digest",
        )
    cases = {}
    for name, cell in report["cells"].items():
        for side, data in cell["arms"].items():
            cases[f"{name}.{side}"] = {
                "scores": {k: s["J"] for k, s in data["scores"].items()},
                "lengths": data["mean_length"],
                "tests": cell.get("tests", {}).get(side),
            }
    check(len(cases) == 32, "coverage")
    page = (root / "pivot-crossbar.html.in").read_text(encoding="utf-8")
    check(page.count("@@RESULTS@@") == 1, "data slot")
    return page.replace(
        "@@RESULTS@@",
        json.dumps(cases, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
