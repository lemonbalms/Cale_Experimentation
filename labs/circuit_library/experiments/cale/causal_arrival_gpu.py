"""Clamp only the terminal prompt state at fixed depths along independent branches."""

import torch

from experiments.cale import axis_runtime as axis
from experiments.cale import causal_arrival as p
from experiments.cale import causal_midway_gpu as early
from experiments.cale import region_runtime as rt
from experiments.cale.causal_stats import check

S = early.SITE
LAST = slice(-1, None)
BASIC = early.BASIC + (("rebuild", "base"),)


def verify_history(d):
    # Causal attention cannot carry a last-token edit backwards, including its controls.
    for tag in p.EDITS[2:]:
        if tag not in d:
            continue
        origin = d["base" if tag.startswith("last") else "via"]
        for s in ("", "_rot1", "_rot2"):
            check(
                torch.equal(d[tag + s][:, :-1], origin[:, :-1]),
                "last token affected prefix",
            )
    check(torch.equal(d["via"][:, :-37], d["base"][:, :-37]), "L21 prefix drift")


def program(i, z, log):
    if i < 21:
        return early.program(i, z, log)
    old = p.FIRST if i == 21 else p.arms(i - 1)
    d = dict(zip(old, z.chunk(len(old)), strict=True))
    if i == 21:
        early.check_prefix(d)
        rt.verify(d, early.BASIC)
        d.pop("src_list")
        d.pop("src_options")
        d["via"] = rt.replace(d["base"], d["all"], S)
        rt.rotated(d, log, "via", "base", S)
        d["rebuild"] = rt.replace(d["via"], d["base"], S)
        check(torch.equal(d["base"][:, -13:], d["via"][:, -13:]), "extra transmission")
    if i in p.DEPTHS:
        idx = str(i)
        x, y = d["base"], d["via"]
        send, cut = "last" + idx, "cut" + idx
        d[send] = rt.replace(x, y, LAST)
        d[cut] = rt.replace(y, x, LAST)
        d["open" + idx] = rt.replace(d[cut], y, LAST)
        check(torch.equal(rt.replace(d[send], x, LAST), x), "undo last injection")
        rt.rotated(d, log, send, "base", LAST)
        rt.rotated(d, log, cut, "via", LAST)
        delta = y[:, -37:].double() - x[:, -37:].double()
        log.setdefault("trace", {})[idx] = {
            k: axis.length(delta[:, s]).tolist()
            for k, s in (
                ("options", S),
                ("instructions", slice(-13, -1)),
                ("last", LAST),
                ("total", slice(None)),
            )
        }
    verify_history(d)
    same = BASIC + tuple(("open" + str(j), "via") for j in p.DEPTHS if j <= i)
    return p.arms(i), d, same


if __name__ == "__main__":
    rt.run(p, program)
