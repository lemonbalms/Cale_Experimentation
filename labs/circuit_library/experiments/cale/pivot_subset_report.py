"""Joint switch and head attribution on the independent paired panels."""

import json

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_relay_report as rr
from experiments.cale import pivot_subset as p
from experiments.cale import pivot_timing_report as timing
from experiments.cale.causal_stats import check


def load(root):
    records = [None] * 384
    hashes = {}
    screen = rr.r.read(root / "pivot-headscan.json", hashes)
    fixed = p.selection(screen)
    for j in range(3):
        obj = rr.r.read(root / "pivot-274" / f"subset-{j}.json", hashes)
        check(
            all(obj[k] == v for k, v in p.metadata(j, screen).items())
            and len(obj["scores"]) == 128
            and (obj["hooks"], obj["paired"], obj["recovery"]) == (8, 8, 13),
            "subset identity",
        )
        records[j::3] = obj["scores"]
    data = {}
    for i, (g, words) in enumerate(zip(p.GROUPS, p.panels(), strict=True)):
        data[g] = {}
        for j, label in enumerate(p.p.PROMPTS):
            start = (2 * i + j) * 96
            data[g][label] = rr.decode(
                words, records[start : start + 96], p.ARMS, p.REPLAYS
            )
    return data, hashes, fixed


def verdict(gates, tests):
    check(len(tests) == 120, "test count")
    outcomes = {}

    def ok(stem):
        keys = [v["pass"] for k, v in tests.items() if k.startswith(stem + ".")]
        check(bool(keys), "missing tests")
        return all(keys)

    for label in p.p.PROMPTS:

        def passed(stem, t=1, label=label):
            return ok(f"{label}.{stem}.{t}")

        def base(t, label=label):
            return gates[label]["pass"] and all(
                passed("base." + k, t) for k in ("abs", "control", "later")
            )

        both = base(0) and base(1)
        tail = base(1) and ok(label + ".tail")
        early = tail and ok(label + ".early")
        outcomes.update(
            {
                f"{label}.base.0": base(0),
                f"{label}.base.1": base(1),
                f"{label}.tail": tail,
                f"{label}.early": early,
                f"{label}.direction": both and ok(label + ".direction"),
                f"{label}.joint": both and early and ok(label + ".joint"),
            }
        )
        for t, trigger in enumerate((base(0), early)):
            add = trigger and passed("selected.add", t)
            cut = trigger and passed("selected.cut", t)
            absolute = trigger and passed("selected.abs", t)
            for name, v in (
                ("add", add),
                ("cut", cut),
                ("absolute", absolute),
                ("selective", add and cut),
                ("sufficient", add and cut and absolute),
            ):
                outcomes[f"{label}.{name}.{t}"] = v
        outcomes[f"{label}.majority"] = outcomes[f"{label}.sufficient.1"] and ok(
            label + ".majority"
        )
        for key in ("over_linear", "over_attention", "over_rest", "type"):
            outcomes[f"{label}.{key}"] = outcomes[f"{label}.selective.1"] and ok(
                label + "." + key
            )
    return outcomes


def profiles(x):
    aliases = {"clean": x["clean"]}
    aliases.update(
        {"send." + bits: x[name] for bits, name in zip(p.p.BITS, p.CELLS, strict=True)}
    )
    out = timing.profile(aliases)
    for t, item in enumerate(out):
        item["joint"] = int(p.joint(x, t).sum())
        item["joint_unfiltered"] = item["patterns"].get("00000101", 0)
    return out


def grade(data, words):
    gates = {
        k: rr.g.grade_pair({m: v[:, None, :] for m, v in x["clean"].items()}, 0)
        for k, x in data.items()
    }
    tests = trio_stats.evaluate(p.terms(data))
    return {
        "gate": gates,
        "words": words,
        "tests": tests,
        "verdict": verdict(gates, tests),
        "scores": {k: rr.summarize(x) for k, x in data.items()},
        "profiles": {k: profiles(x) for k, x in data.items()},
    }


def main(root=p.ROOT):
    data, hashes, fixed = load(root)
    groups = {
        k: grade(data[k], words) for k, words in zip(p.GROUPS, p.panels(), strict=True)
    }
    both = {
        k: all(g["verdict"][k] for g in groups.values())
        for k in groups["274"]["verdict"]
    }
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "selection": fixed,
        "cohorts": groups,
        "replicated": both,
        "across_templates": {
            k[2:]: v and both["B" + k[1:]]
            for k, v in both.items()
            if k.startswith("A.")
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
