"""Independently index each paired intervention by item and test every held-out contrast."""

import json
from pathlib import Path
from statistics import mean

from experiments.cale import causal_beforeadd as p
from experiments.cale import causal_beforeadd_report as report
from experiments.cale import lab_plan, phrase_audit, preflight
from experiments.cale.causal_stats import check

old = phrase_audit.write_audit.old.old
CURRENT = ("beforeadd", "addcheck")


def history():
    seen = phrase_audit.history()
    group = {tuple(sorted(r["list"])) for r in p.old.rows()}
    check(len(group) == 48 and not seen & group, "screen overlap")
    seen.update(group)
    return seen


def collect(rows, z, rec):
    answers = {}
    scores = {}
    choices = {}
    for r in rows:
        b, e, s = r["block"], r["ending"], r["suffix"]
        j = p.FRAMES.index(r["frame"])
        for name, arm in z.items():
            v = arm[r["id"]]
            i = old.winner(v)
            winner = r["list"].index(r["options"][i]) if i >= 0 else 4
            ix = (j, e, s, name)
            answers.setdefault(ix, {})[b] = winner
            scores.setdefault(ix, {})[b] = (
                v[r["options"].index(r["list"][-1])]
                - v[r["options"].index(r["list"][0])]
            )
            choices.setdefault(ix, {})[b] = (
                1 if winner == 3 else -1 if winner == 0 else 0
            )
    for (j, e, s, k), tab in answers.items():
        check(
            set(tab) == set(range(48))
            and [list(tab.values()).count(i) for i in range(5)]
            == rec["positions"][k][j][e][s],
            "position counts",
        )
        check(
            abs(mean(scores[j, e, s, k].values()) - rec["gap"][k][j][e][s]) < 1e-10,
            "physical margins",
        )
    return answers, scores, choices


def verify_entry(actual, values):
    check(abs(actual["ci"][1] - mean(values)) < 1e-10, "observed effect")
    panels = [mean(values[:24]), mean(values[24:])]
    check(
        all(abs(x - y) < 1e-10 for x, y in zip(panels, actual["panels"], strict=True)),
        "panel means",
    )
    check((min(*actual["panels"], actual["ci"][0]) > 0) == actual["passes"], "bound")
    return actual["passes"]


def effect(data, t, j):
    baseline = True
    for e in (0, 1):
        x = [data[j, e, 1, "base"][i] - data[j, e, 0, "base"][i] for i in range(48)]
        baseline &= verify_entry(t["native"][e], x)
    gates = {}
    for name, (u, v) in report.COMPARISONS.items():
        cell = t["contrasts"][name]
        ok = baseline
        for e in (0, 1):
            for s in (0, 1):
                seq = []
                for suffix in ("", "_rot1", "_rot2"):
                    a = data[j, e, s, u + suffix]
                    b = data[j, e, s, v if v == "base" else v + suffix]
                    d = [(b[i] - a[i] if s else a[i] - b[i]) for i in range(48)]
                    if suffix:
                        d = [
                            obs - abs(ctrl) for obs, ctrl in zip(seq[0], d, strict=True)
                        ]
                    seq.append(d)
                for entry, vals in zip(cell["cells"][e][s], seq, strict=True):
                    ok &= verify_entry(entry, vals)
        check(ok == cell["passes"], "intersection gate")
        gates[name] = ok
    return gates


def movements(answers, rec, j):
    out = {}
    for arm in p.EDITS:
        detail = {}
        for tag in ("native", "exchanged", "strict"):
            detail[tag] = [set(), set()]
        for e in range(2):
            for i in range(48):

                def pair(k, e=e, i=i):
                    return tuple(answers[j, e, s, k][i] for s in (0, 1))

                if pair("base") != (0, 3):
                    continue
                detail["native"][e].add(i)
                if pair(arm) != (3, 0):
                    continue
                detail["exchanged"][e].add(i)
                if pair(arm + "_rot1") == pair(arm + "_rot2") == pair("base"):
                    detail["strict"][e].add(i)
        out[arm] = {}
        for label, (a, b) in detail.items():
            info = rec["exchange"][arm][label]
            both = sorted(a & b)
            check(
                [len(a), len(b)] == info["counts"][j]
                and info["lists"][j] == both
                and info["both"][j]
                == [sum(i < 24 for i in both), sum(i >= 24 for i in both)],
                "common items",
            )
            out[arm][label] = both
    return out


def trial(root, k, seen):
    m = old.experiment(k)
    rep = old.experiment(k + "_report")
    path = root / m.NAME
    rec = rep.report(path)
    check(rec == preflight.read(path / "report.json"), "report drift")
    rows, z, _ = report.base.raw(path, m, rep.FROZEN)
    items = {tuple(sorted(r["list"])) for r in rows}
    check(len(items) == 48 and not seen & items, "reused lists")
    for seed in (280170, 280172):
        check(
            not items
            & {tuple(sorted(r["list"])) for r in p.old.prompts.grid.fresh(seed)},
            "reserved",
        )
    seen.update(items)
    answers, gap, wins = collect(rows, z, rec)
    frames = []
    for j, t in enumerate(rec["tests"]):
        g = effect(gap, t["effects"]["score"], j)
        w = effect(wins, t["effects"]["winner"], j)
        both = {k: g[k] and w[k] for k in g}
        shifts = movements(answers, rec, j)
        strict = {
            k: both[k] and {i // 24 for i in shifts[k]["strict"]} == {0, 1}
            for k in p.EDITS
        }
        check(both == t["both"] and strict == t["strict"], "joint endpoints")
        frames.append(
            {"score": g, "winner": w, "both": both, "strict": strict, "moves": shifts}
        )
    return {
        "report": lab_plan.digest(rec),
        "rules": rep.FROZEN,
        "rows": len(rows),
        "scores": lab_plan.digest(z),
        "lists": lab_plan.digest(sorted(items)),
        "raw": [
            lab_plan.digest(preflight.read(path / f"part-{i}.json")) for i in range(3)
        ],
        "frames": frames,
    }


def audit(root):
    seen = history()
    trials = {old.experiment(k).NAME: trial(root, k, seen) for k in CURRENT}
    a, b = trials.values()
    result = [
        {
            tag: [k for k, val in x[tag].items() if val and y[tag][k]]
            for tag in ("score", "winner", "both", "strict")
        }
        for x, y in zip(a["frames"], b["frames"], strict=True)
    ]
    return {
        "disjoint_since_36": len(seen),
        "vectors": sum(t["rows"] * len(p.ARMS) for t in trials.values()),
        "replication": result,
        "trials": trials,
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
