"""Move labels and separators at 23, then test each path from the same LJ state at 24."""

import argparse
from pathlib import Path

import torch

from experiments.cale import carry_gpu as t
from experiments.cale import lab_plan, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import spacing_data as data
from experiments.cale import spacing_native as native
from experiments.cale import spacing_plan as p
from experiments.cale import span_gpu as shared
from experiments.cale.causal_stats import check


def batches(seed, job, tok, lm, spec=p):
    rows, ids, info = spec.batch_inputs(seed, tok)
    check(
        lab_plan.digest(info) == spec.INPUTS[seed]
        and all(layer.ple is None for layer in lm.layers[20:]),
        "alternate input",
    )
    return rows, native.prepare(lm, rows, ids, job), info


def edits(h):
    check(h.shape[0] == 8 and h.shape[1] in (94, 95), "batch")
    y = h[torch.arange(8, device=h.device) ^ 1]
    check(torch.equal(h[:, :-40], y[:, :-40]), "prefix mismatch")
    out = {}
    for key in p.INITIAL:
        where = (
            list(range(-40, 0))
            if key == "full"
            else sorted(i for c in key for i in p.SITES[c])
        )
        check(len(where) == len(set(where)), "duplicate")
        out[key] = t.replace(h, where, y)
        check(torch.equal(t.replace(out[key], where, h), h), "restoration")
    check(
        torch.equal(out["full"], y)
        and torch.equal(t.replace(out["lb"], p.S, y), out["lj"])
        and torch.equal(t.replace(out["ls"], p.B, y), out["lj"])
        and torch.equal(t.replace(out["lu"], p.SITES["v"], y), out["lb"])
        and torch.equal(t.replace(out["lv"], p.SITES["u"], y), out["lb"]),
        "component split",
    )
    return out, y


def initial(layer, b, h):
    raw, y = edits(h)
    base = st.forward(layer, b, h)
    states = {k: st.forward(layer, b, v) for k, v in raw.items()}
    log = {}
    for cut in p.CUTS:
        pos = p.SITES[cut]
        real, *controls = shared.controls(raw["l"], y, pos, log, cut + ".edit")
        check(torch.equal(real, raw["l" + cut]), "conditional swap")
        for j, z in enumerate(controls):
            states[f"{cut}.n{j}"] = st.forward(layer, b, z)
        # Keep the 23 input and thus the 24 contrast identical for both cuts.
        states.update(shared.paths(states["l"], states["lj"], cut, pos, log))
    check(set(states) == set(p.ARMS), "incomplete controls")
    return base.cpu(), {k: states[k].cpu() for k in p.ARMS}, log


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        cli.add_argument(key, type=Path)
    cli.add_argument("job", type=int, choices=range(3))
    cli.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        shared.run_study(
            **vars(cli.parse_args()),
            spec=p,
            reader=data,
            batches=batches,
            splice=initial,
            name="spacing",
        )
