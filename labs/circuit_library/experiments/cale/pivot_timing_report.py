"""Paired 271/272 verdicts and item-level effects with no correct-only filtering."""

import json
from collections import Counter

import numpy as np

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_relay_report as rr
from experiments.cale import pivot_timing as p
from experiments.cale.causal_stats import check


def load(root):
    records = [None] * 384
    hashes = {}
    for job in range(3):
        shard = rr.r.read(root / "pivot-271" / f"timing-{job}.json", hashes)
        check(
            all(shard[k] == v for k, v in p.metadata(job).items())
            and len(shard["scores"]) == 128
            and (shard["hooks"], shard["paired"], shard["recovery"]) == (12, 12, 13),
            "timing identity",
        )
        records[job::3] = shard["scores"]
    return {
        g: {
            label: rr.decode(
                words,
                records[k * 192 + j * 96 : k * 192 + j * 96 + 96],
                p.ARMS,
                p.REPLAYS,
            )
            for j, label in enumerate(p.PROMPTS)
        }
        for k, (g, words) in enumerate(zip(p.GROUPS, p.panels(), strict=True))
    }, hashes


def verdict(gates, tests):
    """A failed original blocks both directions. Keep each contrast's own requirements."""
    check(len(tests) == 128, "test count")
    outcome = {}

    def ok(*names):
        return all(tests[name + "." + m]["pass"] for name in names for m in p.METRICS)

    for label in p.PROMPTS:
        for t in range(2):

            def passed(key, names, t=t, label=label):
                return ok(*(f"{label}.{key}.{n}.{t}" for n in names))

            def save(key, result, t=t, label=label):
                outcome[f"{label}.{key}.{t}"] = result
                return result

            start = save(
                "prefix", gates[label]["pass"] and passed("prefix", ("abs", "control"))
            )
            end = save("post27", start and passed("post27", ("abs", "control")))
            ready = save("later", end and passed("later", ("delta",)))
            for key in ("early", "data"):
                save(key, ready and passed(key, ("delta",)))
            for key in ("tail0", "tail1"):
                save(
                    key, ready and passed(key, ("abs", "control", "remove", "specific"))
                )
        outcome[f"direction.{label}"] = all(
            outcome[f"{label}.later.{t}"] for t in range(2)
        ) and ok(f"direction.{label}")
    for k in ("wording.data", "wording.tail"):
        outcome[k] = all(outcome[f"{label}.later.0"] for label in p.PROMPTS) and ok(k)
    return outcome


def profile(x):
    hits = np.stack([x["send." + b]["other"] for b in p.BITS], axis=-1)
    out = []
    for t in (0, 1):
        rows = hits[:, t]
        labels = ["".join(map(str, row)) for row in rows]
        native = x["clean"]["native"][:, t]
        # Ordered as E00, E01, E10, E11 for each value of the early switch.
        out.append(
            {
                "patterns": dict(sorted(Counter(labels).items())),
                "rows": labels,
                "native": native.tolist(),
                "both_originals": x["clean"]["native"].all(1).astype(int).tolist(),
                "native_and_hit": (native[:, None] * rows).sum(0).tolist(),
                "initial_failure_and_hit": ((1 - native[:, None]) * rows)
                .sum(0)
                .tolist(),
                "either_late_at_early_one": sum(s[4:] == "0111" for s in labels),
                "tail_only_at_early_one": sum(s[4:] == "0101" for s in labels),
                "early_always": sum(s[4:] == "1111" for s in labels),
                "post19_absent_tail_required": sum(s[:4] == "0101" for s in labels),
            }
        )
    return out


def paired(x, y):
    out = {}
    for b in p.BITS:
        a, c = x["send." + b]["other"], y["send." + b]["other"]
        out[b] = {
            key: z.sum(0).tolist()
            for key, z in (
                ("A_only", a * (1 - c)),
                ("B_only", c * (1 - a)),
                ("both", a * c),
                ("neither", (1 - a) * (1 - c)),
            )
        }
    return out


def grade(data, words):
    gates = {
        k: rr.g.grade_pair({m: v[:, None, :] for m, v in x["clean"].items()}, 0)
        for k, x in data.items()
    }
    tests = trio_stats.evaluate(p.terms(data["A"], data["B"]))
    return {
        "gate": gates,
        "tests": tests,
        "verdict": verdict(gates, tests),
        "words": words,
        "scores": {k: rr.summarize(x) for k, x in data.items()},
        "profiles": {k: profile(x) for k, x in data.items()},
        "cross_prompt": paired(data["A"], data["B"]),
    }


def main(root=p.ROOT):
    data, hashes = load(root)
    groups = {
        k: grade(data[k], words) for k, words in zip(p.GROUPS, p.panels(), strict=True)
    }
    both = {
        k: all(g["verdict"][k] for g in groups.values())
        for k in groups["271"]["verdict"]
    }
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "cohorts": groups,
        "replicated": both,
        "across_templates": {
            f"{key}.{t}": all(both[f"{w}.{key}.{t}"] for w in p.PROMPTS)
            for key in ("prefix", "post27", "later", "tail0", "tail1", "early", "data")
            for t in (0, 1)
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
