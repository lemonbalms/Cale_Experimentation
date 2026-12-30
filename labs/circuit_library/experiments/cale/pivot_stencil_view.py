"""Bundle immutable summaries and interactive subset tables without any external service."""

import hashlib
import json

from experiments.cale import (
    pivot_kernel,
    pivot_parcel,
    pivot_stencil,
    pivot_weave,
    preflight,
)
from experiments.cale.causal_stats import check


def study(root, plan, num, name, count):
    d = preflight.read(root / f"pivot-{name}.json")
    files = {"pivot-lattice.json", "pivot-ruler.json"} | {
        f"pivot-{n}/{prefix}-{i}.json"
        for n, prefix in ((406, "lattice"), (num, name))
        for i in range(3)
    }
    check(
        d["count"] == count
        and len(d["frames"]) == 24
        and set(d["hashes"]) == files
        and d["hashes"]["pivot-lattice.json"] == plan.PRIOR
        and d["hashes"]["pivot-ruler.json"] == plan.AXES
        and d["spec"] == plan.spec(),
        "protocol",
    )
    if num == 413:
        check(
            set(d["shared"]) == {f"pivot-412/weave-{i}.json" for i in range(3)},
            "paired study",
        )
    for path, value in (d["hashes"] | d.get("shared", {})).items():
        check(
            hashlib.sha256((root / path).read_bytes()).hexdigest() == value,
            "raw inputs",
        )
    cells = {}
    for k, cell in d["cells"].items():
        out = {a: cell[a] for a in ("eligible", "controls", "means", "verdict")}
        out["tests"] = {
            a: v["mean"]
            for a, v in cell["tests"].items()
            if a.endswith((".phi", ".single"))
        }
        if num != 412:
            out["sites"] = cell["sites"]
            out["wins"] = {
                a: s[k[-1]]["wins"]
                for a, s in d["frames"][k[:-1] + "last"]["scores"].items()
            }
        cells[k] = out
    check(len(cells) == (12 if num == 412 else 24), "cell coverage")
    return cells


def build(root=pivot_stencil.ROOT):
    template = (root / "pivot-stencil.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "unique placeholder")
    data = {
        "a": study(root, pivot_stencil, 410, "stencil", 10224),
        "b": study(root, pivot_kernel, 411, "kernel", 12144),
        "c": study(root, pivot_weave, 412, "weave", 2832),
        "d": study(root, pivot_parcel, 413, "parcel", 5424),
    }
    check(
        data["a"].keys() == data["b"].keys() == data["d"].keys()
        and {k[:-2] for k in data["a"]} == data["c"].keys(),
        "compatible stimuli",
    )
    choices = preflight.read(root / "pivot-weave-choices.json")
    check(
        choices["source"]
        == hashlib.sha256((root / "pivot-weave.json").read_bytes()).hexdigest()
        and set(choices["frames"])
        == {k + "." + cue for k in data["c"] for cue in ("first", "last")},
        "choices source",
    )
    data["choices"] = choices["frames"]
    return template.replace(
        "@@DATA@@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
