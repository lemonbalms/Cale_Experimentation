"""Recombine expert values and stream weights without recomputing the edited input."""

import torch

from experiments.cale import axis_runtime as rt
from experiments.cale import causal_headjoint_gpu as engine
from experiments.cale import causal_writeparts as p
from experiments.cale.causal_stats import check


def multiply(f, g):
    return (f.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)


def factorize(z, h, f, g, site, log, mu):
    check(torch.equal(z[:, site], h + multiply(f, g)), "natural write")
    keys = p.source.EARLY

    def split(x):
        return dict(zip(keys, x.chunk(len(keys)), strict=True))

    d, enter, values, gates = [split(x) for x in (z, h, f, g)]
    norm = mu.double().square().sum()

    def project(x):
        return (rt.dot(x, mu) / norm).tolist()

    def copy(key, x):
        out = d[key].clone()
        out[:, site] = x
        return out

    def unrounded(x, i, j):
        return enter[x].double() + multiply(values[i].double(), gates[j].double())

    exact = {"base": unrounded("base", "base", "base")}
    log["stream"] = {}
    for group in p.SETS:
        k = p.cell("11", group)
        stats = {
            "value_change": rt.length(
                values[k].double() - values["base"].double()
            ).tolist(),
            "gate_change": rt.length(
                gates[k].double() - gates["base"].double()
            ).tolist(),
            "gate_changes": (gates[k] != gates["base"]).flatten(1).sum(1).tolist(),
            "incoming": project(enter[k]),
        }
        log["stream"][group] = stats
        for bits in ("00", "10", "01", "11"):
            i, j = [k if digit == "1" else "base" for digit in bits]
            name = p.cell(bits, group)
            y = enter[k] + multiply(values[i], gates[j])
            exact[name] = unrounded(k, i, j)
            if bits == "11":
                check(torch.equal(y, d[k][:, site]), "edited product")
            else:
                d[name] = copy(k, y)
        if group == "target":
            for a, b in p.REPLAYS:
                d[b] = copy(a, enter[a] + multiply(values[a], gates[a]))
                check(torch.equal(d[b], d[a]), "reconstruction")

    log["unrounded"] = {k: project(v) for k, v in exact.items()}
    log["edges"] = {}
    for label, (x, y) in p.EDGES.items():
        start, end = p.cell(x), p.cell(y)
        a, b = d[start][:, site], d[end][:, site]
        actual = b.double() - a.double()
        intended = exact[end] - exact[start]
        info = {
            "actual": rt.length(actual).tolist(),
            "intended": rt.length(intended).tolist(),
            "error": rt.length(actual - intended).tolist(),
            "projected": project(actual),
            "ideal": project(intended),
        }
        for r, (v, q) in zip(
            p.ROT, rt.rotated_arms(a, b, rt.rotations(a)), strict=True
        ):
            d[r + "_" + label] = copy(start, v)
            info[r] = q
        log["edges"][label] = info
    log["projection"] = {k: project(d[k][:, site]) for k in p.ARMS}
    return torch.cat([d[k] for k in p.ARMS])


def run(module=p):
    engine.run(module, factorize=factorize)


if __name__ == "__main__":
    run()
