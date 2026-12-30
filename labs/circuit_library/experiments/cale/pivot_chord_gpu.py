"""Freeze the algebraic prediction and use the same checked projector interventions."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_chord as p
from experiments.cale import pivot_hinge_gpu as h
from experiments.cale.causal_stats import check

g, base = h.g, h.base


def predict(axes):
    a, b = (torch.tensor(axes[k], dtype=torch.float64) for k in ("JB", "JD"))
    check(
        a.shape == b.shape == (128,)
        and abs(a.norm() - 1) < 1e-9
        and abs(b.norm() - 1) < 1e-9,
        "unit axes",
    )
    z = b - a
    check(z.norm() > 1e-6, "degenerate")
    u = z / z.norm()
    check(abs(u.dot(a + b)) < 1e-8, "common component")
    return u[:, None]


def run(dest, packed, source, folder, job):
    path = dest / f"chord-{job}.json"
    ref = p.ROOT / "pivot-ruler.json"
    check(
        dest.name == "pivot-405"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-chord-inputs.json") == p.spec()
        and g.port.capture.file_hash(ref) == p.PRIOR,
        "sealed reference",
    )
    u = predict(preflight.read(ref)["axes"])
    counters = [[0, 0, 0] for i in range(38)]
    params = restore = meta = None

    def step(layer, lm, head, i, t):
        nonlocal params, restore, meta
        if i < 38:
            base.fold.step(g, layer, lm, head, i, t, counters)
        elif i == 38:
            if params is None:
                base.verify(layer)
                w = layer.linear_attn.out_proj.weight
                restore = h.archive(folder, job, w)
                cpu, meta = h.changes(restore(), u)
                params = {k: v.to(w.device) for k, v in cpu.items()}
            base.cube.prepare(layer, t)
            h.early(layer, t, params, restore, u)
        else:
            h.late(layer, lm, head, t)

    out = g.port.compute(
        packed, source, job, step, prompts=lambda tok: base.encode(tok, job, p.pairs())
    )
    check(
        out["weights"]["source38"] == p.prev.prev.prev.prev.OUTPUT
        and len(out["rows"]) == 24,
        "grid",
    )
    out.update(
        spec=p.spec(),
        prior=p.PRIOR,
        parameter=p.prev.prev.prev.prev.INJECTION,
        positions=[21, 27, 23],
        fold=counters,
        patch=meta,
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
