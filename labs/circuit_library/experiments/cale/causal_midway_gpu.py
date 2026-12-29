"""Intervene twice, letting only the chosen L21 positions cross into base."""

import torch

from experiments.cale import causal_midway as p
from experiments.cale import causal_regions_gpu as first
from experiments.cale import region_runtime as rt
from experiments.cale.causal_stats import check

SITE = first.SITES["options"]
BASIC = (("noop", "base"), ("replay", "base"))
SAME = BASIC + (
    ("rebuild", "base"),
    ("reopen", "all"),
    ("drop_options", "via_list"),
    ("drop_list", "via_options"),
)


def check_prefix(d):
    for k in ("all", "src_list", "all_rot1", "all_rot2"):
        check(torch.equal(d[k][:, :-56], d["base"][:, :-56]), "prefix mismatch")
    check(
        torch.equal(d["src_options"][:, :-37], d["base"][:, :-37]),
        "unexpected upstream choice effect",
    )
    check(torch.equal(d["all"][:, :-37], d["src_list"][:, :-37]), "list drift")


def program(i, z, log):
    if i > 21:
        return p.ARMS, dict(zip(p.ARMS, z.chunk(len(p.ARMS)), strict=True)), SAME
    if i == 19:
        d = {"base": z, "noop": z.clone()}
        for k, site in first.SITES.items():
            d[k if k == "all" else "src_" + k] = rt.exchange(z, site)
        d["replay"] = rt.exchange(d["all"], first.SITES["all"])
        rt.rotated(d, log, "all", "base", first.SITES["all"])
    else:
        d = dict(zip(p.FIRST, z.chunk(len(p.FIRST)), strict=True))
    check_prefix(d)
    if i < 21:
        return p.FIRST, d, BASIC
    rt.verify(d, BASIC)
    d["via"] = rt.replace(d["base"], d["all"], SITE)
    for k in ("list", "options"):
        d["via_" + k] = rt.replace(d["base"], d.pop("src_" + k), SITE)
    d["cut"] = rt.replace(d["all"], d["base"], SITE)
    d["reopen"] = rt.replace(d["cut"], d["all"], SITE)
    d["rebuild"] = rt.replace(d["via"], d["base"], SITE)
    d["drop_list"] = rt.replace(d["via"], d["via_options"], SITE)
    d["drop_options"] = rt.replace(d["via"], d["via_list"], SITE)
    for k in p.EDITS[1:]:
        rt.rotated(d, log, k, p.START[k], SITE)
    return p.ARMS, d, SAME


if __name__ == "__main__":
    rt.run(p, program)
