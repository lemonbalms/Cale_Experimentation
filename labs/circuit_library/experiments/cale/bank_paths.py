"""Cross-list letter transport over one token of a fixed-grid recipient."""

import torch

from experiments.cale import bank_data as data
from experiments.cale import bank_transfer as p
from experiments.cale import hinge_edit as hinge
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

U = p.old.U


def authorize(root):
    gate = preflight.read(p.ROOT / "bank-native.json")
    check(
        gate["eligible"] is True
        and lab_plan.digest(gate)
        == "12a66ee469e48ac141738883979df186006e8e621f7c08f1d89065ba13607758",
        "native gate",
    )
    _, hashes = data.load(root, "base")
    check(hashes == gate["hashes"], "changed data")


def transfer(states, logs):
    for a, b, n in p.PREFIXES:
        check(
            torch.equal(states[str(a)][:, :n], states[str(b)][:, :n]),
            "position control",
        )
    local, cross = logs["local"], logs["cross"]
    hinge.at23(states, "solo", local)
    check(
        torch.equal(states["suffix"], states["1"])
        and torch.equal(states["neutral"], states["2"]),
        "suffix replay",
    )
    cross["prefix23"] = local["prefix23"]
    x = states["l"]
    for name, key in (("same", "12"), ("other", "13")):
        states[name] = hinge.replace(x, U, states[key])
    difference = states["13"][:, U].float() - states["12"][:, U].float()
    plus = x.clone()
    plus[:, U] = (x[:, U].float() + difference).to(x.dtype)
    minus = x.clone()
    minus[:, U] = (x[:, U].float() - difference).to(x.dtype)
    direct, r0, r1 = hinge.controls(x, plus, U, cross, "edit")
    check(torch.equal(direct, plus), "changed another token")
    states.update(delta=direct, minus=minus, drot0=r0, drot1=r1)
    local_delta = (states["lu"][:, U].double() - x[:, U].double()).flatten()
    actual = (direct[:, U].double() - x[:, U].double()).flatten()
    norm = actual.norm() * local_delta.norm()
    logs["cosine"] = float(actual @ local_delta / norm.clamp_min(1e-30))


def expand(states, i, logs):
    if i == 23:
        logs.update(local={}, cross={})
        transfer(states, logs)
        return
    check(i == 24, "layer")
    hinge.at24(states, "solo", logs["local"])
    alt = {"l": states["l"], "lu": states["delta"]}
    hinge.at24(alt, "solo", logs["cross"])
    for name in p.old.PATH:
        states["d." + name] = alt[name]
    check(set(states) == {*map(str, p.ROWS), *p.ARMS}, "branches")
