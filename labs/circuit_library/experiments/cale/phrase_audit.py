"""Verify same-list, two-way choices independently using the option labels on each prompt."""

import json
from pathlib import Path

from experiments.cale import causal_phrases as p
from experiments.cale import causal_phrases_report as report
from experiments.cale import lab_plan, preflight, write_audit
from experiments.cale.causal_stats import check


def history():
    seen = write_audit.history()
    for k in write_audit.CURRENT:
        group = {
            tuple(sorted(r["list"])) for r in write_audit.old.old.experiment(k).rows()
        }
        check(len(group) == 48 and not seen & group, "overlap in prior lists")
        seen.update(group)
    check(len(seen) == 3888, "previous inputs")
    return seen


def answer(row, v):
    high = max(v)
    if v.count(high) > 1:
        return None
    return row["options"][v.index(high)]


def counts(rows, z, rec):
    examples = []
    grouped = {}
    hist = {}
    sums = {}
    for r in rows:
        tag = r["frame"], r["ending"], r["suffix"]
        key = (r["block"], *tag)
        check(key not in grouped, "duplicate question")
        answers = {}
        for name, arm in z.items():
            v = arm[r["id"]]
            a = answer(r, v)
            answers[name] = a
            hist.setdefault((name, *tag), [0] * 5)[
                4 if a is None else r["list"].index(a)
            ] += 1
            gap = (
                v[r["options"].index(r["list"][-1])]
                - v[r["options"].index(r["list"][0])]
            )
            sums[name, *tag] = sums.get((name, *tag), 0) + gap
        grouped[key] = (r, answers)
    for (name, j, e, s), h in hist.items():
        check(
            h == rec["positions"][name][j][e][s]
            and abs(sums[name, j, e, s] / 48 - rec["gap"][name][j][e][s]) < 1e-10,
            "position/gap",
        )
    eligible = []
    for j in p.prompts.ALL:
        hits = {k: [set(), set()] for k in p.EDITS}
        native = []
        for e in (0, 1):
            matches = {k: 0 for k in p.EDITS}
            pairs = []
            for i in range(48):
                u, x = grouped[i, j, e, 0]
                v, y = grouped[i, j, e, 1]
                check(all(u[h] == v[h] for h in p.prompts.FIELDS), "unrelated labels")
                first, last = u["list"][0], u["list"][-1]
                check(last == u["options"][u["gold"]], "target mismatch")
                if x["base"] != first or y["base"] != last:
                    continue
                pairs.append(i)
                for k in p.EDITS:
                    if x[k] == last and y[k] == first:
                        matches[k] += 1
                        if all(
                            x[k + "_" + r] == first and y[k + "_" + r] == last
                            for r in p.ROT
                        ):
                            hits[k][e].add(i)
                            examples.append([j, e, i, k])
            native.append([sum(a <= i < a + 24 for i in pairs) for a in (0, 24)])
            for k in p.EDITS:
                for label, n in (
                    ("native", len(pairs)),
                    ("exchanged", matches[k]),
                    ("strict", len(hits[k][e])),
                ):
                    check(
                        rec["exchange"][k][label]["counts"][j][e] == n, "exchange count"
                    )
        for k in p.EDITS:
            both = hits[k][0] & hits[k][1]
            check(
                sorted(both) == rec["exchange"][k]["strict"]["lists"][j]
                and [sum(a <= i < a + 24 for i in both) for a in (0, 24)]
                == rec["exchange"][k]["strict"]["both"][j],
                "strict overlap",
            )
        correct = [[hist["base", j, e, s][3] for s in (0, 1)] for e in (0, 1)]
        room = min(min(n, 48 - n) for h in correct for n in h)
        # The scalar pass collects endings first. The protocol uses panels first.
        native = [list(col) for col in zip(*native, strict=True)]
        contrast = min(min(h) for h in native)
        ok = room >= 5 and contrast >= 2
        check(
            {"correct": correct, "pairs": native, "room": room, "eligible": ok}
            == rec["native"]["frames"][j],
            "selection",
        )
        if ok:
            eligible.append((-room, -contrast, j))
    check(
        (min(eligible)[-1] if eligible else None) == rec["native"]["selected"],
        "selection order",
    )
    return examples


def verify_trial(root, module, rep, seen):
    path = root / module.NAME
    rec = rep.report(path)
    check(rec == preflight.read(path / "report.json"), "report drift")
    rows, z, _ = report.raw(path, module, rep.FROZEN)
    group = {tuple(sorted(r["list"])) for r in rows}
    check(len(group) == 48 and not group & seen, "list reuse")
    for seed in (280170, 280172):
        reserve = {tuple(sorted(r["list"])) for r in p.prompts.grid.fresh(seed)}
        check(not reserve & group, "reserved list")
    seen.update(group)
    return {
        "report": lab_plan.digest(rec),
        "lists": lab_plan.digest(sorted(group)),
        "rows": len(rows),
        "scores": lab_plan.digest(z),
        "rules": rep.FROZEN,
        "raw": [
            lab_plan.digest(preflight.read(path / f"part-{i}.json")) for i in range(3)
        ],
        "examples": counts(rows, z, rec),
        "selected": rec["native"]["selected"],
    }


def audit(root):
    ref = preflight.read(root / "write-audit.json")
    check(not ref["downstream_candidates"], "factors must advance to L23")
    seen = history()
    rec = verify_trial(root, p, report, seen)
    return {
        "disjoint_since_36": len(seen),
        "vectors": rec["rows"] * len(p.ARMS),
        "trial": rec,
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
