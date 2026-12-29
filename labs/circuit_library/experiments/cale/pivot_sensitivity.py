"""Score the common batch with the identical vocabulary, controls and native threshold."""

import json

from experiments.cale import lab_plan, preflight, trio_stats
from experiments.cale import pivot_gate as g
from experiments.cale import pivot_joint as p
from experiments.cale import pivot_report as r
from experiments.cale.causal_stats import check


def panel(words, records):
    data = {}
    for part in range(2):
        core = [
            {k: v[8 * part : 8 * part + 8] for k, v in rec.items()} for rec in records
        ]
        z = r.array(words, core)
        for i in range(4):
            data[p.TAGS[4 * part + i]] = {k: v[:, i] for k, v in z.items()}
        if part == 0:
            gate = g.grade_pair(z, 0)
        else:
            check(
                all((data["clean"][k] == v).all() for k, v in data["undo"].items()),
                "restore",
            )
    tests = trio_stats.evaluate(p.terms(data))
    return {
        "gate": gate,
        "tests": tests,
        "eligible": {
            tag: gate["pass"]
            and all(t["pass"] for k, t in tests.items() if k.startswith(tag + "."))
            for tag in ("prefix", "post19", "post23", "post27")
        },
        "results": {
            tag: {
                k: (
                    v.sum(0).tolist()
                    if v.dtype.kind == "i"
                    else v.mean(0).round(7).tolist()
                )
                for k, v in group.items()
            }
            for tag, group in data.items()
        },
    }


def main(root=p.ROOT):
    p.study.native(root)
    meta = preflight.read(p.ROOT / "pivot-inputs.json")["meta"]
    records = [None] * 192
    hashes = {}
    for j in range(3):
        obj = r.read(root / "pivot-257" / f"joint-{j}.json", hashes)
        check(
            all(obj[k] == v for k, v in g.metadata(j, meta).items())
            and obj["study"] == lab_plan.digest(p.PLAN)
            and obj["layers"] == 40,
            "identity",
        )
        check(
            len(obj["scores"]) == 64
            and all(
                set(z) == {"top", "values", "letters"}
                and all(len(v) == 16 and v[:2] == v[8:10] for v in z.values())
                for z in obj["scores"]
            ),
            "replay",
        )
        records[j::3] = obj["scores"]
    panels = {
        key: panel(items, records[i * 96 : (i + 1) * 96])
        for i, (key, items) in enumerate(zip(g.p.GROUPS, g.p.panels(), strict=True))
    }
    return {
        "study": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "panels": panels,
        "both": {
            k: all(v["eligible"][k] for v in panels.values())
            for k in panels["257"]["eligible"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, indent=2))
