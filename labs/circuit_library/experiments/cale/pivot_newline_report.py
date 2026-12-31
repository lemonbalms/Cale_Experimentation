"""Paired counterfactuals for two newlines and two prompt wordings."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_littoral_basis as basis
from experiments.cale import pivot_littoral_report as last
from experiments.cale import pivot_newline as p
from experiments.cale import pivot_newline_verify as verify
from experiments.cale.causal_stats import check

core = last.core


def contrasts(d, peer):
    result = last.contrasts(d, peer, p)
    for role in p.MODES:
        for change in ("put", "back"):
            k = f"{role}.{change}."
            a, b, both = (d[k + s] for s in ("user", "assistant", "late"))
            result[k + "vsUser"] = both - a
            result[k + "vsAssistant"] = both - b
            result[k + "userLead"] = a - b
            result[k + "nonadditive"] = both - (a + b)
            result[k + "residual"] = d["whole"] - both
    return result


def decisions(tests, means):
    flags = last.decisions(tests, means, p)
    for role in p.MODES:

        def passes(key, role=role):
            return all(
                tests[f"{role}.{change}.{key}"]["positive"]["passed"]
                for change in ("put", "back")
            )

        # The late pair is compared directly to the full interaction, not just the border.
        main = flags[role + ".path.active"] and flags[role + ".local.late"]
        flags[role + ".confirmed"] = main
        flags[role + ".stronger"] = main and passes("vsUser") and passes("vsAssistant")
        flags[role + ".specific"] = main and passes("peer.late")
    return flags


def cell(jobs, i, z):
    row, data = core.cell(jobs, i, z, design=p, contrasts=contrasts, judge=decisions)
    row["paired"] = last.paired(data, p)
    row["changed"] = {
        k: np.sum([j[i]["changed"][k][z] for j in jobs], axis=0).tolist()
        for k in ("x", "k", "v")
    }
    # Include the original and every tested intervention's actual logit margin.
    for stage in p.READS:
        row[stage]["scores"] = {}
        for arm in p.NAMES:
            values = core.interleave([j[i][stage][arm] for j in jobs], z)
            metrics = core.old.metrics(values)
            row[stage]["scores"][arm] = metrics[:, :3].mean(axis=0).tolist()
    return row, data


def paired_differences(four):
    # For each block and placement, the four prompts share all 96 lists in order.
    first, end, other_first, other_end = four

    def lead(x):
        return x["value.put.userLead"]

    def margin(x):
        return x["both.back.half.border"]

    a = (lead(first) + lead(end)) / 2
    b = -(lead(other_first) + lead(other_end)) / 2
    return {
        "listRank": a,
        "sequenceRank": b,
        "crossover": a + b,
        "weakerThanFirst": margin(first) - margin(end),
        "weakerThanSequence": margin(other_end) - margin(end),
    }


def wording(cells, stage, head, weights):
    aligned = {}
    for row, data in cells:
        key = (row["block"], row["placement"], row["word"], row["cue"])
        check(key not in aligned, "duplicate wording")
        aligned[key] = (row["eligible"], data[stage, head])
    check(len(aligned) == 16, "incomplete wording")
    rows, arrays = [], []
    for block in (1, 2):
        for z in (0, 1):
            a, b = zip(
                *(
                    aligned[block, z, w, cue]
                    for w in p.LABELS
                    for cue in ("first", "last")
                ),
                strict=True,
            )
            d = paired_differences(b)
            tests = core.signed_tests(d, all(a), p.PAIRED, p.FAMILY)
            rows.append(
                {"block": block, "placement": z, "eligible": all(a), "tests": tests}
            )
            arrays.append(np.stack([d[k] for k in p.PAIRED], axis=1))
    matrix = np.stack(arrays).reshape(2, 2, 96, -1).mean(1).reshape(192, -1)
    ci = last.paired_interval(weights, matrix)
    positive = {
        k: sum(r["tests"][k]["positive"]["passed"] for r in rows) for k in p.PAIRED
    }
    return {
        "rows": rows,
        "ci": dict(zip(p.PAIRED, ci.tolist(), strict=True)),
        "positive": positive,
        "rankReplicated": all(positive[k] == 4 for k in p.PAIRED[:3]),
        "weakerReplicated": all(positive[k] == 4 for k in p.PAIRED[3:]),
    }


def fit(cells, stage, head):
    rows = [data[stage, head] for _, data in cells]

    def vector(k):
        return np.concatenate([v[k] for v in rows])

    result = {}
    for role in p.MODES:
        for change in ("put", "back"):
            k = f"{role}.{change}."
            single_sum = vector(k + "user") + vector(k + "assistant")
            joint = vector(k + "late")
            whole = vector("whole")
            result[role + "." + change] = {
                "sumToJoint": basis.errors(single_sum, joint),
                "sumToWhole": basis.errors(single_sum, whole),
                "jointToWhole": basis.errors(joint, whole),
                "earlyToWhole": basis.errors(vector(k + "early"), whole),
                "markersToWhole": basis.errors(vector(k + "markers"), whole),
            }
    return result


def assemble(doc, cells):
    core.assemble(doc, cells, p, interval=last.paired_interval)
    weights = core.draws(p)
    count = 0
    for c, group in enumerate(doc["summary"]):
        panel = [(r, d) for r, d in cells if r["context"] == c]
        group["paired"] = core.add_fields([r["paired"] for r, _ in panel])
        for stage in p.STAGES:
            if stage in p.READS:
                group[stage]["scores"] = {
                    arm: np.mean(
                        [r[stage]["scores"][arm] for r, _ in panel], axis=0
                    ).tolist()
                    for arm in p.NAMES
                }
            for h in ("7", "6"):
                slot = group[stage][h]
                pairs = wording(panel, stage, h, weights)
                slot["wording"] = pairs
                slot["fit"] = fit(panel, stage, h)
                count += sum(len(t) for r in pairs["rows"] for t in r["tests"].values())
    check(count == p.PAIR_TAILS, "wording family")
    doc["tails"] = [p.TAILS, count]
    return doc


def run(root=p.ROOT):
    jobs, doc = verify.load(root)
    cells = [cell(jobs, i, z) for i in range(p.CELLS) for z in (0, 1)]
    return assemble(doc, cells)


if __name__ == "__main__":
    doc = core.old.stable(run())
    full.atomic(
        p.ROOT / "pivot-newline.json",
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n",
    )
    for label, s in zip(p.PANELS, doc["summary"], strict=True):
        v = s["live"]["7"]
        print(
            label,
            s["eligible"],
            [v["verdict"][role + ".confirmed"] for role in p.MODES],
            v["wording"]["positive"],
        )
