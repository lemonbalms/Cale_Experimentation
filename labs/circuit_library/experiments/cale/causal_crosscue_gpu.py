"""Apply fixed direction changes to all four receivers, never index by their label."""

from functools import partial

import torch

from experiments.cale import causal_crosscue as p
from experiments.cale import causal_flow_gpu as prior
from experiments.cale import causal_gridfit_gpu as fit
from experiments.cale import relay_runtime
from experiments.cale.causal_stats import check

base = prior.base


def batches(rows, lm, tok, phase, *, module):
    expected = fit.verify(tok, module.SEED)
    _, blocks = prior.cue.prior.batches(rows, lm, tok, phase, size=4)
    for i, b in enumerate(blocks):
        g = rows[i * 4 : i * 4 + 4]
        check(
            b["x"].tolist() == [expected[r["id"]] for r in g]
            and len({r["suffix"] for r in g}) == 1,
            "preflight mismatch",
        )
        b["audit"].update(
            suffix=g[0]["suffix"], tokens=module.RULES["tokens"], basis=p.DIGEST
        )
    return rows, blocks


def directions(raw):
    check(p.basis.prior.digest(raw) == p.DIGEST, "fit changed")
    return {
        mode + "_" + name: torch.from_numpy(v)
        for mode, values in zip(p.SCALES, (raw, p.basis.scaled(raw)), strict=True)
        for name, v in zip(p.fit.KEYS, values, strict=True)
    }


def edit(h, diag, vectors, *, device=None):
    device = h.device if device is None else device
    x, at = base.line.positions(diag, h.device, 2, 43)
    orig = h[x, at]
    a = orig.flatten(2).to(device)
    sign = 1 - 2 * diag["suffix"]
    states = {}
    for name, mu in vectors.items():
        check(mu.shape == a.shape[1:] and sign in (-1, 1), "alignment")
        change = sign * mu.to(device)
        desired = (a.double() + change).to(a.dtype)
        actual = desired.double() - a.double()
        size = actual.flatten(1).norm(dim=1)
        check((size > 0).all(), "no intervention")
        diag[name + "_norm"] = size.tolist()
        states[name] = h.clone()
        states[name][x, at] = desired.view_as(orig).to(h.device)
        for tag, step in (("a", 257), ("b", 911)):
            k = name + "_" + tag
            v, diag[k + "_error"] = base.line.gpu.matched(
                a, actual.roll(step, -1), desired
            )
            states[k] = h.clone()
            states[k][x, at] = v.view_as(orig).to(h.device)
    return states


def run(module=p):
    torch.set_num_threads(2)
    args = base.line.gpu.link.parser()
    raw = p.basis.fit(args["out"].parent / p.fit.NAME)
    make = partial(edit, vectors=directions(raw), device="cuda")
    with relay_runtime.bounded():
        base.run(
            args,
            module,
            prior.cue.prior.prior.no_change,
            partial(prior.launch, build=make),
            build=partial(batches, module=module),
        )


if __name__ == "__main__":
    run()
