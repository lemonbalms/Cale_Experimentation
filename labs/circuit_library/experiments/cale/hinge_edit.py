"""Expand one target at outputs 23 and 24. Never replace a peer state."""

import torch

from experiments.cale import hinge_data as data
from experiments.cale import hinge_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale.carry_gpu import replace
from experiments.cale.causal_stats import check
from experiments.cale.span_gpu import controls


def authorize(root):
    gate = preflight.read(p.ROOT / "hinge-native.json")
    check(
        gate["passed"] is True
        and lab_plan.digest(gate)
        == "3bb827f790c215229f01604fdbb25884a8bead2311618e84a0a7bead1ae46e69",
        "gate",
    )
    _, hashes = data.collect(root, "base")
    check(hashes == gate["hashes"], "changed baseline")


def insert(states, key, recipient, values):
    check(key not in states and values.shape == recipient[:1].shape, "target")
    states[key] = torch.cat([values, recipient[1:]])
    check(torch.equal(states[key][1:], recipient[1:]), "peer change")


def count(x, y):
    return int((x != y).flatten(2).any(-1).sum())


def at23(s, mode, log):
    a, b, c = (s[k][:1] for k in "012")
    log["prefix23"] = [count(a[:, :-40], b[:, :-40]), count(a[:, :-26], c[:, :-26])]
    l = replace(a, p.L, b)
    insert(s, "l", s["0"], l)
    for name, pos in (("lu", p.U), ("lv", p.V)):
        insert(s, name, s["0"], replace(l, pos, b))
    if mode == "batch":
        return
    direct, r0, r1 = controls(l, b, p.U, log, "edit")
    check(torch.equal(s["lu"][:1], direct), "LU change")
    for name, h in {
        "u": replace(a, p.U, b),
        "v": replace(a, p.V, b),
        "lw": replace(l, p.W, b),
        "rot0": r0,
        "rot1": r1,
        "suffix": replace(a, slice(-40, None), b),
        "neutral": replace(a, slice(-40, None), c),
    }.items():
        insert(s, name, s["0"], h)
    for tag, old, new in (("reverse", "1", "0"), ("second", "4", "5")):
        for arm, pos in (("l", p.L), ("lu", p.L + p.U), ("lv", p.L + p.V)):
            insert(s, f"{tag}.{arm}", s[old], replace(s[old][:1], pos, s[new][:1]))


def at24(s, mode, log):
    a, b = s["l"][:1], s["lu"][:1]
    log["outside24"] = [count(a[:, :-39], b[:, :-39]), count(a[:, -38:], b[:, -38:])]
    for name, old, new in (("block", "lu", "l"), ("keep", "l", "lu")):
        x, y = s[old][:1], s[new][:1]
        key = f"u.{name}"
        if mode == "batch":
            insert(s, key, s[old], replace(x, p.U, y))
            continue
        direct, r0, r1 = controls(x, y, p.U, log, name)
        insert(s, key, s[old], direct)
        insert(s, key + "0", s[old], r0)
        insert(s, key + "1", s[old], r1)
        for site, pos in (("v", p.V), ("w", p.W)):
            insert(s, site + "." + name, s[old], replace(x, pos, y))
        undo = "u.rescue" if name == "block" else "u.revert"
        insert(s, undo, s[key], replace(s[key][:1], p.U, x))
        check(torch.equal(s[undo], s[old]), "restore all states")
    log["only_u"] = torch.equal(replace(a, p.U, b), b)


def expand(states, mode, i, log):
    check(mode in p.MODES and i in (23, 24), "scope")
    (at23 if i == 23 else at24)(states, mode, log)
    if i == 24:
        arms = p.CORE if mode == "batch" else p.SITE + p.AUX + p.PATH
        check(set(states) == {*map(str, p.ROWS), *arms}, "coverage")
