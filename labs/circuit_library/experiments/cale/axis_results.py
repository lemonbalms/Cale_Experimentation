"""Shared reconstruction and signed readouts on balanced particle pairs."""

import numpy as np

from experiments.cale import causal_writeredit as origin
from experiments.cale import causal_writeredit_report as old
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

grid = old.grid
STUDY = ("erase", "ctrl1", "ctrl2", "rot1", "rot2")


def raw(out, module, frozen, *, arms=None, replays=(("erase", "replay"),)):
    rules = module.contract()
    rows = module.rows()
    check(
        preflight.read(out / "rules.json") == rules
        and lab_plan.digest(rules) == frozen,
        "protocol",
    )
    scores = {k: {} for k in module.ARMS}
    proj = {k: {} for k in (origin.ARMS if arms is None else arms)}
    diagnostics = []
    for shard in origin.weight.order.SHARDS:
        group = [r for r in rows if r["block"] % 3 == int(shard)]
        d = preflight.read(out / f"part-{shard}.json")
        check(
            d["rules"] == frozen
            and d["rows"] == lab_plan.digest(group)
            and set(d["scores"]) == set(scores),
            "shard",
        )
        check(
            d["shape"] == [2048, 4096]
            and d["columns"] == 128
            and len(d["norms"]) == 3
            and np.allclose(d["norms"], origin.NOMINEE["norms"], rtol=1e-6, atol=0)
            and max(abs(x / d["norms"][0] - 1) for x in d["norms"]) < 0.01,
            "unmatched weights",
        )
        check(
            [rid for b in d["diagnostics"] for rid in b["ids"]]
            == [r["id"] for r in group],
            "prompt order",
        )
        for k, v in d["scores"].items():
            old.gate.correct(group, v)
            scores[k].update(v)
        for b in d["diagnostics"]:
            check(
                b["basis"] == origin.prior.DIGEST
                and b["tokens"] == module.RULES["tokens"]
                and len(b["ids"]) == len(b["offsets"]) == 4
                and all(
                    x[:2] == [25, 28]
                    and x[2] in (36, 37)
                    and x[3:] == [x[2] + 19, x[2] + 43, x[2] + 56]
                    for x in b["offsets"]
                ),
                "token sites",
            )
            check(set(b["projection"]) == set(proj), "projection arms")
            for k, v in b["projection"].items():
                check(len(v) == 4 and np.isfinite(v).all(), "invalid projection")
                proj[k].update(zip(b["ids"], v, strict=True))
            diagnostics.append(b)
    for x in (scores, proj):
        check(
            x["noop"] == x["base"] == x["restore"]
            and all(x[u] == x[v] for u, v in replays),
            "not restored",
        )
    if arms is None:
        for k in origin.GROUPS:
            check(
                proj[k] == proj["via_" + k] and proj["base"] == proj["cut_" + k],
                "partial state",
            )
    return rows, scores, by_id(proj, rows), diagnostics


def by_id(proj, rows):
    return {
        k: np.array([v[r["id"]] for r in rows]).reshape(48, 2, 2, 4)
        for k, v in proj.items()
    }


def decide(x, n):
    # Absolute value precedes averaging. Each control is compared on the same list.
    tests = {"effect": x[0]}
    for k, v in zip(STUDY[1 : len(x)], x[1:], strict=True):
        tests[k] = x[0] - abs(v)
    return grid.cue.tests(tests, n)


def specificity(x):
    return x[:, :, 0] - abs(x[:, :, 1:]).mean(2)


def paired(values, e):
    return {k: v[:, e, 1] - v[:, e, 0] for k, v in values.items()}


def winner_values(wins):
    return {k: (v == 3).astype(float) - (v == 0) for k, v in wins.items()}


def shifts(wins):
    out = {}
    for k, v in wins.items():
        ref = wins["base"]
        if k.startswith("repair_"):
            h = k.split("_")[-1]
            ref = wins[h if h in origin.GROUPS else "erase"]
        old_correct = ref == np.array([3, 0, 0, 3])
        new_correct = v == np.array([3, 0, 0, 3])
        out[k] = {
            "changed": (v != ref).sum(0).tolist(),
            "gained": (new_correct & ~old_correct).sum(0).tolist(),
            "lost": (old_correct & ~new_correct).sum(0).tolist(),
        }
    return out


def describe(x):
    a = np.asarray(x)
    check(a.size > 0 and np.isfinite(a).all(), "invalid values")
    return [float(a.min()), float(a.mean()), float(a.max())]
