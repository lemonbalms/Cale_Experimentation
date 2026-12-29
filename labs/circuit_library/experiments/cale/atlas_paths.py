"""Add the frozen contrast to a recipient without consulting a donor state."""

import torch

from experiments.cale import atlas_data as data
from experiments.cale import atlas_plan as p
from experiments.cale import hinge_edit as hinge
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

L, U = p.prev.old.L, p.prev.old.U


def authorize(root):
    gate = preflight.read(p.ROOT / "atlas-native.json")
    check(
        gate["eligible"] is True
        and lab_plan.digest(gate)
        == "6d65fcd4159f0d2adb9273168a05c870c6d3c9d962d7f2294b707b070ee4741b",
        "baseline",
    )
    check(data.load(root, "base")[1] == gate["hashes"], "changed data")


def add(x, d):
    check(x[:, U].shape == d.shape and x.dtype == torch.bfloat16, "shape")
    out = x.clone()
    out[:, U] = (x[:, U].float() + d).to(x.dtype)
    return out


def frozen(a, b, c, d, pair, directions, log):
    """Only 0,1,4,5 are allowed here. Directions may contain just the three synthesized pairs."""
    l = hinge.replace(a, L, b)
    reverse = hinge.replace(b, L, a)
    second = hinge.replace(c, L, d)
    v = directions[pair]
    target = p.WRONG[pair]
    w = directions[target] if target in directions else -directions[target[::-1]]
    w = w * (v.norm() / w.norm())
    plus = add(l, v)
    wrong = add(l, w)
    actual = (plus[:, U].double() - l[:, U].double()).norm()
    other = (wrong[:, U].double() - l[:, U].double()).norm()
    log["wrong_ratio"] = float(other / actual)
    direct, r0, r1 = hinge.controls(l, plus, U, log, "edit")
    return {
        "l": l,
        "reverse.l": reverse,
        "second.l": second,
        "reverse": add(reverse, -v),
        "second": add(second, v),
        "add": direct,
        "minus": add(l, -v),
        "wrong": wrong,
        "rot0": r0,
        "rot1": r1,
    }


def expand(s, i, logs, *, pair, direct, star):
    if i == 23:
        for a, b, n in p.PREFIXES:
            check(torch.equal(s[str(a)][:, :n], s[str(b)][:, :n]), "prefix")
        for method in p.methods(pair):
            logs[method] = {
                "prefix23": [
                    hinge.count(s["0"][:, :n], s[str(j)][:, :n])
                    for j, n in ((1, 54), (2, 68))
                ]
            }
            versions = frozen(
                s["0"],
                s["1"],
                s["4"],
                s["5"],
                pair,
                direct if method == "direct" else star,
                logs[method],
            )
            for key, value in versions.items():
                if key in ("l", "reverse.l", "second.l"):
                    check(key not in s or torch.equal(s[key], value), "shared control")
                    s[key] = value
                elif key in ("reverse", "second"):
                    s[key + "." + method] = value
                else:
                    s[method + "." + key] = value
        # Compute the prompt-specific benchmark only after all frozen edits.
        s["paired"] = add(s["l"], s["13"][:, U].float() - s["12"][:, U].float())
        return
    check(i == 24, "layer")
    for method in p.methods(pair):
        subset = {"l": s["l"], "lu": s[method + ".add"]}
        hinge.at24(subset, "solo", logs[method])
        for name in p.prev.old.PATH:
            s[method + "." + name] = subset[name]
    check(set(s) == p.keys(pair), "arms")
