"""231. Replay the complete previous sweep by conditioning U before each layer."""

import json
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, limb_trace, preflight
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
LAYERS = limb_trace.LAYERS
LOW = "0" * len(LAYERS)
HIGH = "1" * len(LAYERS)
PROBES = {280439: "duet-231a", 280442: "duet-231b"}


def select(indices, on="1", off="0"):
    indices = tuple(indices)
    check(
        len(set(indices)) == len(indices) and set(indices) <= set(LAYERS), "layer set"
    )
    return "".join(on if i in indices else off for i in LAYERS)


def legacy():
    paths = {"l": LOW, "u1": HIGH}
    for i in LAYERS:
        paths[f"until.{i}"] = select(range(25, i + 1))
        paths[f"after.{i}"] = select(range(i + 1, 40))
        paths[f"only.{i}"] = select([i])
        paths[f"skip.{i}"] = select([i], "0", "1")
    return paths


PROTOCOL = {
    "sampling": "All previous 230 rows in order. Replay every schedule and both restored endpoints. No additional independent observations.",
    "method": "Run each distinct schedule prefix once per question. Immediately before every block replace position 55 from the specified native crossing trajectory, preserving every other position. Require identical hidden prefix through 55 after the forward. An undo exchanges that position twice before running both native endpoints.",
    "gate": "Every one of 64 score vectors on each of 48 lists must equal the previous four scores exactly. Stop on any mismatch.",
    "layers": LAYERS,
    "paths": legacy(),
    "panels": PROBES,
}


def reference(root, seed, j):
    name = f"{limb_trace.PANELS[seed]}/trace-{j}.json"
    data = preflight.read(root / name)
    check(
        lab_plan.digest(data)
        == preflight.read(ROOT / "limb-trace.json")["hashes"][name]
        and data["seed"] == seed
        and data["job"] == j,
        "reference",
    )
    return data


def main(root):
    hashes = {}
    count = 0
    for seed, panel in PROBES.items():
        for j in range(3):
            name = f"{panel}/probe-{j}.json"
            old = reference(root, seed, j)
            rec = preflight.read(root / name)
            hashes[name] = lab_plan.digest(rec)
            check(
                rec["rules"] == lab_plan.digest(PROTOCOL)
                and rec["seed"] == seed
                and rec["job"] == j
                and rec["blocks"] == old["blocks"] == list(range(j, 24, 3))
                and rec["source"] == lab_plan.digest(old),
                "identity",
            )
            for z, prev in zip(rec["scores"], old["scores"], strict=True):
                arr = np.array(list(z.values()))
                check(
                    z == prev
                    and set(z) == set(limb_trace.KEYS)
                    and arr.shape == (64, 4)
                    and np.isfinite(arr).all(),
                    "sweep replay",
                )
                count += 1
    check(count == 48, "list count")
    return {
        "probe": lab_plan.digest(PROTOCOL),
        "hashes": hashes,
        "reused": count,
        "vectors": 64 * count,
        "scores": 256 * count,
        "eligible": True,
    }


if __name__ == "__main__":
    print(json.dumps(main(ROOT), indent=2))
