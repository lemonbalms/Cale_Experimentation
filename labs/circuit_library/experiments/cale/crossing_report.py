"""Rebuild each conclusion from list-level score vectors, retaining all failures."""

import json

import numpy as np

from experiments.cale import crossing_data as d
from experiments.cale import crossing_plan as p
from experiments.cale import crossing_stats as stats
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

GATE = "e6b02f244eec71c3dab0cfb30a0712edf325d6e5158db4f14b0edc9d24862cb9"


def verified(root, phases=("full", "position")):
    native, hashes = d.baseline(root)
    gate = preflight.read(p.ROOT / "crossing-native.json")
    check(
        lab_plan.digest(gate) == GATE and gate["eligible"] and gate["hashes"] == hashes,
        "native changed",
    )
    source = p.reference()
    out = {s: [{"clean": x} for x in native[s]] for s in p.SEEDS}
    for phase in phases:
        for seed in p.SEEDS:
            info = d.inputs()[str(seed)]
            for j in range(3):
                obj, h = d.record(root, seed, j, phase, info)
                hashes.update(h)
                check(
                    obj["gate"] == GATE
                    and obj["matrices"] == source
                    and obj["replayed"]
                    == (list(p.old.SITES) if phase == "full" else []),
                    "parameter mismatch",
                )
                for item, row in zip(out[seed][j::3], obj["rows"], strict=True):
                    check(
                        set(row) == set(d.tags(phase))
                        and item["clean"] == row["clean"],
                        "replay",
                    )
                    for z in row.values():
                        d.scores(z, len(item["clean"]))
                    item.update(row)
    return out, hashes


def original(rows, panels):
    # Balanced reference layouts alone, never count their matched variants as new lists.
    y = np.array([[r["prompt_gold"] for r in panel[:4]] for panel in panels])
    check(y.shape == (96, 4), "layouts")
    clean = np.array([r["clean"][:4] for r in rows])
    results = {}
    for tag in ("clean", *p.EDITS):
        cells = {}
        joint = np.ones_like(y, dtype=bool)
        screens = {}
        for word in p.MAPS:
            dest = np.array([p.ABC.index(c) for c in word])[y]
            z = (
                clean
                if tag == "clean"
                else np.array([r[word + "." + tag + ".all"][:4] for r in rows])
            )
            m = strength(z, dest)
            hit = m["choice"] > 0
            joint &= hit
            screens[word] = {
                "hit": hit.sum(0).tolist(),
                "retained": (m["win"] == y).sum(0).tolist(),
                "gap": m["margin"].mean(0).round(8).tolist(),
            }
            for i, a in enumerate(p.ABC):
                key = a + word[i]
                slices = []
                for slot in range(2):
                    ix = (y == i) & ((np.arange(4) // 2) == slot)
                    check(ix.sum() == 48, "cell count")
                    slices.append(
                        {
                            "hit": int(hit[ix].sum()),
                            "retained": int((m["win"][ix] == i).sum()),
                            "gap": round(float(m["margin"][ix].mean()), 8),
                        }
                    )
                cells[key] = slices
        source = {}
        for i, a in enumerate(p.ABC):
            source[a] = [
                int(joint[(y == i) & ((np.arange(4) // 2) == slot)].sum())
                for slot in range(2)
            ]
        results[tag] = {
            "rules": screens,
            "directed": cells,
            "all_by_source": source,
            "all_three": joint.sum(0).tolist(),
            "both_orders": [int(joint[:, q : q + 2].all(1).sum()) for q in (0, 2)],
        }
    return results


def sample(data, g):
    return [r for s in p.GROUPS[g] for r in data[s]], [
        r for s in p.GROUPS[g] for r in p.generate(s)
    ]


def main(root, *, physical=False):
    raw, hashes = verified(root, ("full",) if physical else ("full", "position"))
    groups = {}
    for g in p.GROUPS:
        rows, panels = sample(raw, g)
        groups[g] = {
            "balanced": original(rows, panels),
            **stats.assess(
                stats.matched(rows, panels, physical=physical), physical=physical
            ),
        }
    first = groups["251"]["families"]
    return {
        "gate": GATE,
        "physical_only": physical,
        "unrun_position_tests_per_group": 66 if physical else 0,
        "rules": lab_plan.digest(p.RULES),
        "hashes": hashes,
        "groups": groups,
        "replicated": {
            key: all(obj["families"][key] for obj in groups.values()) for key in first
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--physical", action="store_true")
    print(
        json.dumps(
            main(p.ROOT, physical=parser.parse_args().physical),
            indent=2,
            allow_nan=False,
        )
    )
