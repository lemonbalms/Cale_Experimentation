"""Show measured score differences for both independent experiments offline."""

import hashlib
import json

from experiments.cale import pivot_valve as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    valve = preflight.read(root / "pivot-valve.json")
    polar = preflight.read(root / "pivot-polar.json")
    check(
        valve["spec"] == p.spec()
        and polar["spec"] == p.prev.spec()
        and valve["hashes"]["pivot-polar.json"] == p.PRIOR
        and valve["cells"].keys() == polar["cells"].keys(),
        "manifests",
    )
    for report, n, key, previous in (
        (valve, 398, "valve", "polar"),
        (polar, 397, "polar", "crossbar"),
    ):
        paths = [f"pivot-{previous}.json"] + [
            f"pivot-{no}/{k}-{j}.json"
            for no, k in ((n, key), (n - 1, previous))
            for j in range(3)
        ]
        for file in paths:
            check(
                hashlib.sha256((root / file).read_bytes()).hexdigest()
                == report["hashes"][file],
                "sealed input",
            )
    data = {}
    for key, v in valve["cells"].items():
        u = polar["cells"][key]
        for side, row in v["arms"].items():
            data[key + "." + side] = {
                "gain": v["gain"],
                "pre": row["pre"],
                "after": row["after"],
                "polar": {k: r["J"] for k, r in u["arms"][side]["scores"].items()},
                "valve": {k: r["J"] for k, r in row["scores"].items()},
                "polarTest": u.get("tests", {}).get(side),
                "valveTest": v.get("tests", {}).get(side),
            }
    check(len(data) == 32, "arms")
    page = (root / "pivot-valve.html.in").read_text(encoding="utf-8")
    check(page.count("@@RESULTS@@") == 1, "data slot")
    return page.replace(
        "@@RESULTS@@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
