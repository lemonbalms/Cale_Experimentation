"""Pack actual four-way scores, keeping path rows and repeated diagnostics distinct."""

import json

import numpy as np

from experiments.cale import companions_plan as c
from experiments.cale import companions_report as probe
from experiments.cale import lab_plan, preflight
from experiments.cale import single_data as d
from experiments.cale import single_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.span_figure import pack


def panel(root, g, *, paths=True, peers=True):
    a, b = [d.reference(root, k) for k in p.COHORTS[g]]
    rows = a[0] + b[0]
    ref = preflight.read(root / "single-native.json")[g]
    check(ref["references"] == a[2] + b[2], "wrong native")
    indices = d.select(rows, "failure")
    arr = np.concatenate([a[1], b[1]])[indices].reshape(96, 4, 8, 4)
    diagnostic = d.diagnostic(
        arr.reshape(*d.FAIL, 4),
        np.array([rows[i]["prompt_gold"] for i in indices]).reshape(d.FAIL),
    )
    check(ref["diagnostic"] == diagnostic, "wrong original summary")
    cards = []
    for k in range(96):
        keys = rows[p.ROWS * k : p.ROWS * (k + 1)]
        cards.append(
            {
                "question": keys[0]["question"],
                "options": keys[2]["options"],
                "failure": [v["letters"] for v in keys[p.MAIN : p.MAIN + 8]],
                "path": [[v["letters"], v["options"]] for v in keys[:8]],
                "seed": p.COHORTS[g][k // 48],
                "block": k % 48,
            }
        )
    out = {"lists": cards, "native": pack(arr), "conditions": diagnostic["conditions"]}
    if paths:
        summary = preflight.read(root / "single-audit.json")
        check(
            summary["plan"] == lab_plan.digest(p.RULES)
            and summary["native"]
            == lab_plan.digest(preflight.read(root / "single-native.json")),
            "invalid path input",
        )
        halves = [d.half(root, k) for k in p.COHORTS[g]]
        check(
            summary["studies"][g]["files"] == halves[0][2] + halves[1][2],
            "path identity",
        )
        z = np.concatenate([h[1] for h in halves], axis=1)
        check(
            np.array_equal(z[0], np.concatenate([a[1], b[1]])[d.select(rows, "path")]),
            "wrong native path",
        )
        out["path"] = pack(z.transpose(1, 0, 2))
        out["gates"] = summary["replicated"]
    if peers:
        trial = preflight.read(root / "companions-audit.json")
        hs = [probe.half(root, k) for k in p.COHORTS[g]]
        check(
            trial["plan"] == lab_plan.digest(c.RULES)
            and hs[0][2] + hs[1][2] == trial["studies"][g]["files"],
            "missing batch control",
        )
        z = {name: np.array([h[name] for h in hs[0][0] + hs[1][0]]) for name in c.MODES}
        check(
            probe.analyze(z)["presentations"] == trial["studies"][g]["presentations"],
            "batch scores drift",
        )
        groups = [np.stack([z[f"{i}{y}"][:, 0] for i in range(4)], 1) for y in (0, 3)]
        groups.extend([np.stack([z[k][:, 0] for k in c.SOLO], 1), z["mix"][:, :4]])
        out["peers"] = pack(np.stack(groups, 1))
    return out


def build(root=p.ROOT, *, paths=True, peers=True):
    data = {
        "keys": p.KEYS,
        "groups": {g: panel(root, g, paths=paths, peers=peers) for g in p.COHORTS},
    }
    template = (root / "single_view.html.in").read_text()
    check(template.count("{{MEASUREMENTS}}") == 1, "template")
    return template.replace(
        "{{MEASUREMENTS}}",
        json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", r"\u003c"),
    )


if __name__ == "__main__":
    print(build(), end="")
