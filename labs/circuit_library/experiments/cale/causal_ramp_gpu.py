"""Perturb one position at L38. Compare two contexts at the identical BF16 midpoint."""

import torch

from experiments.cale import causal_arrival_gpu as prev
from experiments.cale import causal_ramp as p
from experiments.cale import region_runtime as rt
from experiments.cale.causal_stats import check

S = prev.LAST
CONTEXT = slice(-37, -1)
SAME = prev.BASIC + (("reset", "base"), ("open", "via"))


def mix(a, b, n):
    return (((100 - n) / 100) * a.double() + (n / 100) * b.double()).to(a.dtype)


def dose(d, log, key, source, target):
    x = d[source]
    a, b = x[:, S], d[target][:, S]
    full = b.double() - a.double()
    norm = rt.rt.length(full)
    check((norm > 0).all(), "zero last change")
    zero = mix(a, b, 0)
    check(torch.equal(zero, a), "nonzero start")
    check(
        all(
            torch.equal(t, a)
            for t, _ in rt.rt.rotated_arms(a, zero, rt.rt.rotations(a))
        ),
        "zero control",
    )
    for level in p.LEVELS:
        k = key + str(level)
        z = mix(a, b, level)
        delta = z.double() - a.double()
        size = rt.rt.length(delta)
        error = (size / (norm * (level / 100)) - 1).abs()
        check((error <= 0.05).all(), "dose tolerance")
        cos = rt.rt.dot(delta, full) / (norm * size)
        d[k] = x.clone()
        d[k][:, S] = z
        rt.rotated(d, log, k, source, S)
        log["edits"][k].update(fraction=(size / norm).tolist(), direction=cos.tolist())
    check(torch.equal(d[key + "100"][:, S], b), "endpoint")


def verify(d):
    check(torch.equal(d["base"][:, :-37], d["via"][:, :-37]), "V prefix")
    for k in p.EDITS[2:]:
        for suffix in ("_rot1", "_rot2") if k in p.DIRECT else ("", "_rot1", "_rot2"):
            z = d[k + suffix]
            if k in p.DIRECT:
                check(torch.equal(z[:, :-37], d["base"][:, :-37]), "context prefix")
            else:
                x = d["via" if k in p.BACK else "base"]
                check(torch.equal(z[:, :-1], x[:, :-1]), "last edit leaked")


def program(i, z, log):
    if i <= 21:
        return prev.program(i, z, log)
    keys = p.ARMS if i == 39 else p.MIDDLE
    d = dict(zip(keys, z.chunk(len(keys)), strict=True))
    if i < 38:
        prev.verify_history(d)
        return keys, d, prev.BASIC
    if i == 38:
        dose(d, log, "last", "base", "via")
        dose(d, log, "cut", "via", "base")
        d["reset"] = rt.replace(d["last100"], d["base"], S)
        d["open"] = rt.replace(d["cut100"], d["via"], S)
        check(torch.equal(d["last50"][:, S], d["cut50"][:, S]), "midpoint")
        for control, start, end in (
            ("prefix", "last50", "cut50"),
            ("unprefix", "cut50", "last50"),
        ):
            d[control] = rt.replace(d[start], d[end], CONTEXT)
            check(torch.equal(d[control], d[end]), "context scope")
            rt.rotated(d, log, control, start, CONTEXT)
            del d[control]
            for rot in p.ROT:
                check(
                    torch.equal(d[control + "_" + rot][:, S], d[start][:, S]),
                    "context changed last",
                )
    verify(d)
    return p.ARMS, d, SAME


if __name__ == "__main__":
    rt.run(p, program)
