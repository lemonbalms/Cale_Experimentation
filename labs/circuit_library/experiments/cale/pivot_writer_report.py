"""Test two target values independently and audit every single-list score."""

import json
import re

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_relay_report as rr
from experiments.cale import pivot_writer as p
from experiments.cale.causal_stats import check


def load(root):
    hashes = {}
    package = None
    records = [None] * 192
    for j in range(3):
        obj = rr.r.read(root / "pivot-267" / f"writer-{j}.json", hashes)
        check(
            all(obj[k] == v for k, v in p.metadata(j).items())
            and len(obj["scores"]) == 64
            and obj["basis"] == p.BASIS
            and obj["replay"] == 40
            and obj["hooks"] == 6,
            "identity",
        )
        marker = {"sha256": obj["writer"], "bytes": obj["bytes"]}
        package = package or marker
        check(
            package == marker
            and re.fullmatch("[a-f0-9]{64}", marker["sha256"])
            and 524296 < marker["bytes"] < 525000,
            "package",
        )
        records[j::3] = obj["scores"]
    return (
        [
            rr.decode(
                words, records[96 * i : 96 * (i + 1)], p.TAGS, (("clean", "undo"),)
            )
            for i, words in enumerate(p.panels())
        ],
        hashes,
        package,
    )


def grade(x):
    native = rr.g.grade_pair({k: v[:, None, :] for k, v in x["clean"].items()}, 0)
    tests = trio_stats.evaluate(p.terms(x))
    outcomes = {
        tag: rr.passed(native, tests, tag)
        for tag in ("set", "post27", "later", "route")
    }
    outcomes["post27"] &= outcomes["set"]
    for tag in ("later", "route"):
        outcomes[tag] &= outcomes["post27"]
    summary = {
        op: {
            "switch": p.pair(x, op, "other").sum(0).tolist(),
            "keep": p.pair(x, op, "native", True).sum(0).tolist(),
            "restore": p.pair(x, op, "native").sum(0).tolist(),
            "gap": p.pair(x, op, "target_gap").mean(0).tolist(),
        }
        for op in p.OPERATIONS
    }
    joint = {
        tag: {"directions": v.sum(0).tolist(), "both": int(v.all(1).sum())}
        for tag, v in p.chains(x).items()
    }
    return {
        "gate": native,
        "results": rr.summarize(x),
        "verdict": outcomes,
        "joint": joint,
        "directed": summary,
        "tests": tests,
    }


def main(root=p.ROOT):
    data, hashes, package = load(root)
    groups = {g: grade(x) for g, x in zip(p.GROUPS, data, strict=True)}
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "package": package,
        "cohorts": groups,
        "both": {
            k: all(v["verdict"][k] for v in groups.values())
            for k in groups["267"]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
