"""Render the registered contrasts for each prefix and each study, with no external resources."""

import json

import numpy as np

from experiments.cale import pivot_carry_report as c
from experiments.cale import pivot_midpoint_report as m
from experiments.cale import pivot_quartet_report as q
from experiments.cale.causal_stats import check


def middle(root):
    report = m.p.preflight.read(root / "pivot-midpoint.json")
    rows, hashes, _, _ = m.read(root)
    check(report["hashes"] == hashes, "midpoint inputs")
    items = []
    for i, group in enumerate(m.p.samples()[1:]):
        x = m.old.outcome(group, rows[i * 96 : i * 96 + 96])
        for j, label in enumerate(m.ARMS):
            s = report["cohorts"][m.p.GROUPS[i]]["scores"][label]
            check(
                np.array_equal(s["own"], x["own"][:, j].sum(0))
                and np.allclose(
                    s["own_gap"], x["own_gap"][:, j].mean(0), rtol=0, atol=5.1e-8
                ),
                "midpoint result",
            )
        cols = [
            m.ARMS.index(k)
            for k in (
                "pair.zero",
                "pair.mid",
                "clean",
                "pair.delta",
                "pair.swap",
                "undo",
            )
        ]
        curves = x["own_gap"][..., 1][:, cols, :].mean(2)
        items.extend(
            [[pair, means] for pair, means in zip(group, curves.tolist(), strict=True)]
        )
    return items


def quartet(root):
    report = m.p.preflight.read(root / "pivot-quartet.json")
    raw = {cue: q.read(root, cue) for cue in ("last", "first")}
    check(report["hashes"] == {cue: a[1] for cue, a in raw.items()}, "quartet inputs")
    items = []
    for i, group in enumerate(q.p.groups()):
        columns = []
        for cue, rows in raw.items():
            x = q.decode(group, rows[0][i * 96 : i * 96 + 96], cue)
            for k, (vals, denom) in q.contrasts(x, "margin").items():
                if k not in ("included", "excluded", "adjusted"):
                    continue
                v = vals.mean(1) / denom
                tests = report["cohorts"]["AB"[i]]["tests"]
                check(
                    abs(tests[f"{cue}.{k}.margin"]["mean"] - v.mean()) < 1e-8,
                    "quartet effect",
                )
                columns.append(v)
        items.extend(
            [
                [words, line]
                for words, line in zip(
                    group, np.stack(columns, 1).tolist(), strict=True
                )
            ]
        )
    return items


def paths(root):
    report = m.p.preflight.read(root / "pivot-carry.json")
    raw = {k: c.read(root, k) for k in ("target", "control")}
    check(report["hashes"] == {k: a[1] for k, a in raw.items()}, "path inputs")
    items = []
    for i, group in enumerate(c.p.groups()):
        columns = []
        for k, rows in raw.items():
            x = q.decode(group, rows[0][i * 96 : i * 96 + 96], "last")
            for j, path in enumerate(c.p.PATHS):
                vals = q.identity(x["scores"], 1 + 3 * j) / 6
                expected = report["cohorts"]["AB"[i]]["by_receiver"]["margin"][k][path]
                check(
                    np.allclose(vals.mean(0), expected, rtol=0, atol=1e-10),
                    "path effect",
                )
                columns.append(vals.mean(1))
        items.extend(
            [
                [words, line]
                for words, line in zip(
                    group, np.stack(columns, 1).tolist(), strict=True
                )
            ]
        )
    return items


def build(root=m.p.ROOT):
    data = [middle(root), quartet(root), paths(root)]
    check(all(len(d) == 192 for d in data), "cohort size")
    template = (root / "pivot-rival.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace(
        "@@DATA@@", json.dumps(data, separators=(",", ":"), allow_nan=False)
    )


if __name__ == "__main__":
    print(build(), end="")
