"""Test which post-19 reads alter the answer while recomputing the recipients."""

import json

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_edge as p
from experiments.cale import pivot_relay_report as rr
from experiments.cale.causal_stats import check


def load(root):
    records = [None] * 192
    hashes = {}
    mirrors = (("clean", "undo"), ("add.all", "post27"), ("block.all", "post19"))
    for j in range(3):
        obj = rr.r.read(root / "pivot-265" / f"edge-{j}.json", hashes)
        check(
            all(obj[k] == v for k, v in p.metadata(j).items())
            and len(obj["scores"]) == 64
            and (obj["hooks"], obj["paired"], obj["recovery"]) == (8, 8, 13),
            "shard",
        )
        records[j::3] = obj["scores"]
    return [
        rr.decode(words, records[i * 96 : (i + 1) * 96], p.TAGS, mirrors)
        for i, words in enumerate(p.panels())
    ], hashes


def grade(x):
    gate = rr.g.grade_pair({k: v[:, None, :] for k, v in x["clean"].items()}, 0)
    tests = trio_stats.evaluate(p.terms(x))
    groups = [u + "_" + v for u, v in p.CONTRASTS]
    verdict = {
        tag: rr.passed(gate, tests, tag)
        for tag in (
            "prefix",
            "post19",
            "post23",
            "post27",
            "later",
            "receiver",
            *groups,
        )
    }
    for k in ("post19", "post23", "post27"):
        verdict[k] &= verdict["prefix"]
    verdict["later"] &= verdict["post27"]
    verdict["receiver"] &= verdict["later"]
    for k in groups:
        verdict[k] &= verdict["receiver"]
    rows = {}
    for tag in p.ROUTES:
        active = x["add." + tag]["other"]
        blocked = x["block." + tag]["other"]
        start = x["post19"]["other"]
        end = x["post27"]["other"]
        rows[tag] = {
            "before_failure_to_win": ((1 - start) * active).sum(0).tolist(),
            "before_win_to_loss": (start * (1 - active)).sum(0).tolist(),
            "after_win_to_loss": (end * (1 - blocked)).sum(0).tolist(),
            "after_failure_to_win": ((1 - end) * blocked).sum(0).tolist(),
            "both_contrasts_on_same_item": ((1 - start) * active * end * (1 - blocked))
            .sum(0)
            .tolist(),
        }
    return {
        "gate": gate,
        "verdict": verdict,
        "tests": tests,
        "results": rr.summarize(x),
        "transitions": rows,
    }


def main(root=p.ROOT):
    data, hashes = load(root)
    cohorts = {g: grade(x) for g, x in zip(p.GROUPS, data, strict=True)}
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "cohorts": cohorts,
        "both": {
            k: all(v["verdict"][k] for v in cohorts.values())
            for k in cohorts["265"]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
