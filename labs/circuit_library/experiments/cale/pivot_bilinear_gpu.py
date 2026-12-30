"""Confirm the factorial path on new lists and intervene directly on the product."""

import json
from functools import partial

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_bilinear as p
from experiments.cale import pivot_corners_gpu as base
from experiments.cale.causal_stats import check

g = base.g


def targets(inputs):
    a, b, c, d = inputs.double().T
    peer = torch.arange(len(inputs), device=a.device) ^ 1
    cross = (c - a) * (d - b)
    return torch.stack((c * d - cross, c * d + cross, (a * b)[peer]), dim=1).to(
        inputs.dtype
    )


def alternatives(lm, head, items, mode, key, d, here, peer, w, x, z):
    if mode != "insert" or key != "both":
        return
    factors = torch.stack(
        [part[k][:, 241] for part in (here, peer) for k in ("gate", "up")], dim=1
    )
    values = targets(factors)
    check(
        x.dtype == torch.bfloat16
        and values[:, 2].equal(d["input"][torch.arange(64, device=x.device) ^ 1, 241]),
        "peer product",
    )
    last = {"last": torch.zeros(64, device=x.device, dtype=torch.long)}
    for i, label in enumerate(p.EDITS):
        change = x.clone()
        change[:, 241] = values[:, i]
        altered = g.edit.project(change, w)
        state = g.plane.states(d, altered)
        movement = altered.double() - d["shared"].double()
        changed = state.double() - d["final"].double()
        ctrl, reflection = g.ferry.reflect(d["shared"], altered)
        alt = g.plane.states(d, ctrl)
        check(bool(torch.isfinite(state).all()), "finite intervention")
        items[label] = {
            "value": values[:, i].tolist(),
            "scores": g.base.output(lm, head, state[:, None], last),
            "mirror": g.base.output(lm, head, alt[:, None], last),
            "reflection": reflection.tolist(),
            "energy": torch.stack(
                (movement.square().sum(1), changed.square().sum(1)), dim=1
            ).tolist(),
        }
        change[:, 241] = d["input"][:, 241]
        check(
            change.equal(d["input"]) and g.edit.project(change, w).equal(d["shared"]),
            "undo product",
        )


def step(layer, lm, head, i, t):
    if i != 39:
        g.step(layer, lm, head, i, t)
        return
    meta = {k: {} for k in p.prev.SOURCES}
    extra = {}

    def observer(site, *args):
        base.observe(meta[site], *args)
        if site == "h5":
            alternatives(lm, head, extra, *args)

    g.step(layer, lm, head, i, t, observers={k: partial(observer, k) for k in meta})
    t["out"].update(trace=meta, extra=extra)


def run(dest, packed, source, folder, job):
    path = dest / f"bilinear-{job}.json"
    ref = p.ROOT / "pivot-corners.json"
    prior = preflight.read(ref)
    check(
        dest.name == "pivot-391"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-bilinear-inputs.json") == p.spec(),
        "manifest",
    )
    check(
        prior["spec"] == p.prev.spec() and prior["pilot"]["eligible"],
        "native wording threshold",
    )

    def prompts(tok):
        return [p.prev.encode(tok, words, label) for words, label in p.layout(job)]

    out = g.port.compute(packed, source, job, step, prompts=prompts)
    out.update(spec=p.spec(), prior=g.port.capture.file_hash(ref))
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
