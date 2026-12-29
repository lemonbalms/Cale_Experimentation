"""Rebuild the two non-overlapping panels, including all native errors and ties."""

import json

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_replica as p
from experiments.cale import pivot_report as r
from experiments.cale.causal_stats import check


def reassemble(shards, tag=None):
    z = [None] * 192
    for j, obj in enumerate(shards):
        vals = obj["scores"] if tag is None else obj["scores"][tag]
        check(len(vals) == 64 and obj["job"] == j, "output shard")
        z[j::3] = vals
    return [
        r.array(words, z[k * 96 : k * 96 + 96]) for k, words in enumerate(p.panels())
    ]


def metadata(job, meta):
    return {
        "job": job,
        "plan": lab_plan.digest(p.GATE),
        "input": lab_plan.digest(meta),
        "items": [w for words in p.panels() for w in words[job::3]],
    }


def verify(root):
    meta = preflight.read(p.ROOT / "pivot-inputs.json")["meta"]
    p.verify(meta)
    hashes = {}
    raw = [r.read(root / "pivot-257" / f"native-{j}.json", hashes) for j in range(3)]
    for j, obj in enumerate(raw):
        expected = metadata(j, meta)
        check(all(obj[k] == v for k, v in expected.items()), "changed panel")
    return raw, hashes


def grade_pair(z, j, *, ignored=False):
    checks = []
    for t in range(2):
        opposite = ignored and t == 1
        hits = z["other" if opposite else "native"][:, j, t]
        gaps = z["target_gap" if opposite else "gap"][:, j, t]
        blocks = hits.reshape(4, 24).sum(1)
        m = gaps.reshape(4, 24).mean(1)
        checks.append(
            {
                "wins": int(hits.sum()),
                "blocks": blocks.tolist(),
                "gap": m.tolist(),
                "pass": bool(
                    hits.sum() >= 80 and (ignored or (min(blocks) >= 17 and min(m) > 0))
                ),
            }
        )
    return {"sides": checks, "pass": all(x["pass"] for x in checks)}


def grade(z):
    return {
        name: grade_pair(z, j, ignored=name == "ignored")
        for j, name in enumerate(p.p.NAMES)
    }


def main(root=p.ROOT):
    raw, hashes = verify(root)
    groups = dict(zip(p.GROUPS, map(grade, reassemble(raw)), strict=True))
    return {
        "hashes": hashes,
        "groups": groups,
        "eligible": {k: all(v[k]["pass"] for v in groups.values()) for k in p.p.NAMES},
        "plan": lab_plan.digest(p.GATE),
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, indent=2))
