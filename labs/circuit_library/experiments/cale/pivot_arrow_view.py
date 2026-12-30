"""Build one offline figure from the three verified interchange reports."""

import hashlib
import json

from experiments.cale import (
    pivot_arrow,
    pivot_context_gap,
    pivot_deposit,
    pivot_inlet,
    preflight,
)
from experiments.cale.causal_stats import check


def study(root, num, plan, name):
    d = preflight.read(root / f"pivot-{name}.json")
    refs = {"pivot-lattice.json", "pivot-ruler.json"} | {
        f"pivot-{s}/{label}-{j}.json"
        for label, s in (("lattice", 406), (name, num))
        for j in range(3)
    }
    check(
        set(d["hashes"]) == refs
        and d["spec"] == plan.spec()
        and d["hashes"]["pivot-lattice.json"] == plan.PRIOR
        and d["hashes"]["pivot-ruler.json"] == plan.AXES,
        "preregistered sources",
    )
    for path, digest in d["hashes"].items():
        check(
            hashlib.sha256((root / path).read_bytes()).hexdigest() == digest,
            "changed input",
        )
    cells = {}
    for k, v in d["cells"].items():
        rows = [d["frames"][k[:-1] + q] for q in ("first", "last")]
        cells[k] = {
            "means": v["means"],
            "tests": {
                key: val["mean"]
                for key, val in v["tests"].items()
                if key.split(".")[0] in ("first", "last")
            },
            "wins": {
                a: record[k[-1]]["wins"] for a, record in rows[1]["scores"].items()
            },
            "gates": v.get("gates"),
            "verdict": v["verdict"],
            "sources": v.get("sources"),
            "energy": [f.get("energy") for f in rows],
            **{a: v[a] for a in ("eligible", "sites", "controls") if a in v},
        }
    check(len(cells) == len(d["frames"]) == 24, "coverage")
    return cells


def build(root=pivot_arrow.ROOT):
    template = (root / "pivot-arrow.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    data = {
        str(n): study(root, n, p, key)
        for n, p, key in [
            (407, pivot_arrow, "arrow"),
            (408, pivot_inlet, "inlet"),
            (409, pivot_deposit, "deposit"),
        ]
    }
    gap = preflight.read(root / "pivot-context-gap.json")
    check(
        gap["spec"] == pivot_context_gap.spec() and gap["count"] == 96,
        "paired protocol",
    )
    for tag, name, num in [("discovery", "inlet", 408), ("held_out", "deposit", 409)]:
        check(len(gap[tag]) == 12, "paired rows")
        for j in range(3):
            k = f"pivot-{num}/{name}-{j}.json"
            check(
                hashlib.sha256((root / k).read_bytes()).hexdigest() == gap["hashes"][k],
                "paired inputs",
            )
    data["cross"] = {k: gap[k] for k in ("discovery", "held_out")}
    return template.replace(
        "@@DATA@@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
