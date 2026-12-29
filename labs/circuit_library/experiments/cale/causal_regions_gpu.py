"""Independent insertion from base and reversal from full, at the same L19 sites."""

from experiments.cale import causal_regions as p
from experiments.cale import region_runtime as rt

SITES = {"list": slice(-56, -37), "options": slice(-37, -13), "all": slice(-56, -13)}
SAME = (
    ("base", "noop"),
    ("base", "replay"),
    ("base", "rebuild"),
    ("options", "undo_list"),
    ("list", "undo_options"),
)


def program(layer, z, log):
    if layer != 19:
        return p.ARMS, dict(zip(p.ARMS, z.chunk(len(p.ARMS)), strict=True)), SAME
    d = {"base": z, "noop": z.clone()}
    for k in p.FORWARD:
        d[k] = rt.exchange(z, SITES[k])
        rt.rotated(d, log, k, "base", SITES[k])
    for k in p.BACK:
        site = SITES[k.removeprefix("undo_")]
        d[k] = rt.replace(d["all"], z, site)
        rt.rotated(d, log, k, "all", site)
    d["replay"] = rt.exchange(d["all"], SITES["all"])
    d["rebuild"] = rt.replace(d["undo_options"], z, SITES["list"])
    return p.ARMS, d, SAME


if __name__ == "__main__":
    rt.run(p, program)
