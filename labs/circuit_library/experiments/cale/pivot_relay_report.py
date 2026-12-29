"""Reassemble disjoint shards and apply prespecified, joint directional criteria."""

import json

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_gate as g
from experiments.cale import pivot_relay as p
from experiments.cale import pivot_report as r
from experiments.cale.causal_stats import check


def validate(rec, tags, replays):
    check(
        set(rec) == {"letters", "top", "values"}
        and all(len(x) == 2 * len(tags) for x in rec.values()),
        "score size",
    )
    for mirror, source in replays:
        i, j = (2 * tags.index(name) for name in (mirror, source))
        check(all(x[i : i + 2] == x[j : j + 2] for x in rec.values()), "restoration")


def decode(words, records, tags, replays):
    check(len(words) == len(records) == 96 and len(tags) % 4 == 0, "shape")
    for rec in records:
        validate(rec, tags, replays)
    data = {}
    for k in range(0, len(tags), 4):
        scores = [
            {key: values[2 * k : 2 * k + 8] for key, values in rec.items()}
            for rec in records
        ]
        z = r.array(words, scores)
        for j, tag in enumerate(tags[k : k + 4]):
            data[tag] = {key: a[:, j] for key, a in z.items()}
    return data


def summarize(data):
    return {
        tag: {
            k: (
                v.sum(0).tolist()
                if v.dtype.kind == "i"
                else v.mean(0).round(8).tolist()
            )
            for k, v in row.items()
        }
        for tag, row in data.items()
    }


def passed(gate, tests, label):
    found = [
        item["pass"] for name, item in tests.items() if name.startswith(label + ".")
    ]
    check(bool(found), "missing family " + label)
    return gate["pass"] and all(found)


def grade(x):
    native = g.grade_pair({k: v[:, None, :] for k, v in x["clean"].items()}, 0)
    tests = trio_stats.evaluate(p.terms(x))
    outcomes = {
        label: passed(native, tests, label)
        for label in (
            "prefix",
            "post19",
            "post23",
            "post27",
            "later",
            "late",
            "route",
            *(k for k, _ in p.CONTRASTS),
        )
    }
    for k in ("post19", "post23", "post27", "late"):
        outcomes[k] &= outcomes["prefix"]
    for k in ("route", "later"):
        outcomes[k] &= outcomes["post27"]
    for k, _ in p.CONTRASTS:
        outcomes[k] &= outcomes["route"]
    pairs = p.chain(x)
    return {
        "gate": native,
        "results": summarize(x),
        "tests": tests,
        "verdict": outcomes,
        "joint": {
            "directions": pairs.sum(0).tolist(),
            "both": int(pairs.all(1).sum()),
            "both_blocks": pairs.all(1).reshape(4, 24).sum(1).tolist(),
        },
    }


def load(root):
    records = [None] * 192
    hashes = {}
    for j in range(3):
        s = r.read(root / "pivot-261" / f"relay-{j}.json", hashes)
        check(
            all(s[k] == v for k, v in p.metadata(j).items())
            and (s["replay"], s["hooks"]) == (40, 8),
            "identity",
        )
        check(len(s["scores"]) == 64, "shard")
        records[j::3] = s["scores"]
    return [
        decode(
            group,
            records[96 * i : 96 * i + 96],
            p.TAGS,
            (("clean", "undo"), ("post27", "rescue")),
        )
        for i, group in enumerate(p.panels())
    ], hashes


def main(root=p.ROOT):
    data, hashes = load(root)
    results = {g: grade(x) for g, x in zip(p.GROUPS, data, strict=True)}
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "cohorts": results,
        "both": {
            k: all(x["verdict"][k] for x in results.values())
            for k in results[p.GROUPS[0]]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
