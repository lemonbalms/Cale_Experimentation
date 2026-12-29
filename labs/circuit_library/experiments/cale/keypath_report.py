"""242–243. Verify sealed inputs before grading any observed contrasts."""

import json

from experiments.cale import keypath_data as data
from experiments.cale import keypath_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check
from experiments.cale.keypath_stats import grade

NATIVE = "1425cdaf1c5d1231e17ce63544e6ded7c7026ac83ff7b63a674123b51edf4206"


def authorize(root):
    g = preflight.read(p.ROOT / "keypath-native.json")
    check(
        lab_plan.digest(g) == NATIVE
        and g["eligible"]
        and g["rules"] == lab_plan.digest(p.RULES),
        "original gate",
    )
    check(g["hashes"] == data.load(root, "base")[1], "original drift")
    return g


def main(root):
    native = authorize(root)
    check(data.main(root) == native, "native gate")
    base, _ = data.load(root, "base")
    edits, hashes = data.load(root, "edit")
    out = {}
    for g in p.COHORTS:
        rows, y, z = data.group(edits, g)
        for a, b in zip(rows, data.group(base, g)[0], strict=True):
            data.replay(a, b)
        out[g] = grade(rows, y, z)
    check(
        sum(len(g["tests"]) for g in out.values()) + 16 <= p.RULES["budget"], "family"
    )
    return {
        "hashes": hashes,
        "rules": lab_plan.digest(p.RULES),
        "native": NATIVE,
        "groups": out,
        "verdict": {
            k: all(v["verdict"][k] for v in out.values()) for k in out["242"]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
