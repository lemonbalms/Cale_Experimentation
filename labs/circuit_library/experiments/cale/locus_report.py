"""Check all original, matrix and suffix replays before computing any verdict."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import locus_data as data
from experiments.cale import locus_plan as p
from experiments.cale import locus_stats as stats
from experiments.cale.causal_stats import check


def checked(root):
    native = preflight.read(p.ROOT / "locus-native.json")
    check(lab_plan.digest(native) == data.NATIVE_HASH and native["eligible"], "gate")
    base, b = data.load(root, "base")
    check(b == native["hashes"], "different native files")
    edit, e = data.load(root, "edit")
    for seed in p.SEEDS:
        for item, ref in zip(edit[seed], base[seed], strict=True):
            data.replay(item, ref)
    return edit, b | e


def diagnostics(rows):
    result = {}
    for mode in p.MODES:
        result[mode] = {}
        for k in p.COMPONENTS:
            log = [r["diagnostics"][mode][k] for r in rows]
            trials = np.array([r["controls"] for r in log])
            result[mode][k] = {
                "median_magnitude": round(
                    float(np.median([x["magnitude"] for x in log])), 8
                ),
                "max_ratio_error": round(float(abs(trials[:, :, 0] - 1).max()), 8),
                "max_absolute_cosine": round(float(abs(trials[:, :, 1]).max()), 8),
            }
    return result


def main(root):
    edit, hashes = checked(root)
    out = {}
    for name in p.COHORTS:
        rows, y = data.group(edit, name)
        out[name] = stats.grade(rows, y) | {"rotations": diagnostics(rows)}
    replicated = {
        k: all(v["verdict"][k] for v in out.values()) for k in out["246"]["verdict"]
    }
    check(all(len(v["tests"]) == 104 for v in out.values()), "family")
    return {
        "rules": lab_plan.digest(p.RULES),
        "native": data.NATIVE_HASH,
        "hashes": hashes,
        "groups": out,
        "replicated": replicated,
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
