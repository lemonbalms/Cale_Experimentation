"""Validate donor identity, estimate directional success and grade two lexical tasks."""

import json
import re

import numpy as np

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_dial as p
from experiments.cale import pivot_relay_report as relay
from experiments.cale.causal_stats import check


def load(root):
    hashes = {}
    basis = None
    records = [None] * 192
    coordinates = [None] * 192
    for j in range(3):
        obj = relay.r.read(root / "pivot-263" / f"dial-{j}.json", hashes)
        check(
            all(obj[k] == v for k, v in p.metadata(j).items())
            and obj["replay"] == 40
            and len(obj["scores"]) == len(obj["coordinates"]) == 64,
            "identity",
        )
        basis = basis or obj["basis"]
        energy = np.asarray(basis["energy"])
        check(
            obj["basis"] == basis
            and re.fullmatch("[0-9a-f]{64}", basis["sha256"])
            and basis["shape"][:2] == [2, 8]
            and energy.shape == (8,)
            and np.isfinite(energy).all()
            and np.min(energy) > 0,
            "fit",
        )
        records[j::3] = obj["scores"]
        coordinates[j::3] = obj["coordinates"]
    a = np.asarray(coordinates)
    check(a.shape == (192, 4) and np.isfinite(a).all(), "projection")
    for row in records:
        check(
            set(row) == {"letters", "top", "values"}
            and all(len(z) == 64 for z in row.values()),
            "record",
        )
    return records, a, basis, hashes


def lexical(words, records, k):
    positions = [4 * i + 2 * k + t for i in range(16) for t in (0, 1)]
    subset = [
        {field: [v[i] for i in positions] for field, v in row.items()}
        for row in records
    ]
    return relay.decode(words, subset, p.TAGS, (("clean", "restore"),))


def grade(words, records, coords):
    family = {}
    data = {}
    for k, name in enumerate(p.NAMES):
        x = lexical(words, records, k)
        a = coords[:, k * 2 : k * 2 + 2]
        family.update({name + "." + t: v for t, v in p.terms(x, a).items()})
        data[name] = (x, a)
    results = trio_stats.evaluate(family)
    out = {}
    for name, (x, a) in data.items():
        tests = {
            key.split(".", 1)[1]: v
            for key, v in results.items()
            if key.startswith(name + ".")
        }
        gate = relay.g.grade_pair({k: v[:, None, :] for k, v in x["clean"].items()}, 0)
        passes = {
            tag: relay.passed(gate, tests, tag)
            for tag in ("sign", "mirror", "post27", "write", "erase", "joint")
        }
        passes["mirror"] &= passes["sign"]
        passes["post27"] &= passes["mirror"]
        passes["joint"] &= passes["post27"] and passes["write"]
        chain = p.chain(x)
        out[name] = {
            "gate": gate,
            "verdict": passes,
            "tests": tests,
            "results": relay.summarize(x),
            "joint": {
                "directions": chain.sum(0).tolist(),
                "both": int(chain.all(1).sum()),
            },
            "projection": {
                "min": a.min(0).tolist(),
                "max": a.max(0).tolist(),
                "mean": a.mean(0).tolist(),
            },
        }
    return out


def main(root=p.ROOT):
    records, a, basis, hashes = load(root)
    groups = {
        g: grade(items, records[i * 96 : i * 96 + 96], a[i * 96 : i * 96 + 96])
        for i, (g, items) in enumerate(zip(p.GROUPS, p.panels(), strict=True))
    }
    across = {
        name: {
            t: all(z[name]["verdict"][t] for z in groups.values())
            for t in groups["263"][name]["verdict"]
        }
        for name in p.NAMES
    }
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "basis": basis,
        "cohorts": groups,
        "both": across,
        "lexical": {t: all(v[t] for v in across.values()) for t in across["side"]},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
