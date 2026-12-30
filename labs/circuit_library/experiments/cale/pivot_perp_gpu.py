"""A score-blind paired orthogonal rotation at the actual shared output."""

import json
from functools import partial

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_bilinear_gpu as prior
from experiments.cale import pivot_perp as p
from experiments.cale.causal_stats import check

g = prior.g


def perpendicular(z, changed):
    n, d = z.shape
    check(changed.shape == z.shape and d >= 64 and d % 64 == 0, "dimensions")
    x = z.double()
    delta = changed.double() - x
    order = torch.argsort(x.abs(), dim=1, stable=True)
    sorted_delta = delta.gather(1, order)
    ix = torch.arange(d, device=x.device)
    mask = torch.tensor(p.SHIFTS, device=x.device)[:, None]
    signed = torch.where(ix & mask == 0, 1.0, -1.0)
    a = sorted_delta[:, ix ^ mask] * signed
    direction = torch.empty_like(a).scatter_(2, order[:, None, :].expand_as(a), a)
    variants = torch.stack((x[:, None] + direction, x[:, None] - direction), dim=2).to(
        z.dtype
    )
    step = variants.double() - x[:, None, None]
    norm = delta.norm(dim=1)
    length = step.norm(dim=3)
    dot = (step * delta[:, None, None]).sum(-1)
    size = norm[:, None, None]
    # A zero-length control for a moving source has unit relative error.
    error = torch.where(size == 0, torch.zeros_like(length), (length / size - 1).abs())
    cosine = torch.where(
        length * size > 0, dot.abs() / (length * size), torch.zeros_like(length)
    )
    best = torch.maximum(error, cosine).amax(-1).argmin(1)
    row = torch.arange(n, device=x.device)
    geometry = torch.stack(
        [
            norm,
            best.double(),
            length[row, best, 0],
            dot[row, best, 0],
            length[row, best, 1],
            dot[row, best, 1],
        ],
        dim=1,
    )
    return variants[row, best], geometry


def measure(lm, head, out, key, d, z):
    variants, geometry = perpendicular(d["shared"], z)
    last = {"last": torch.zeros(64, device=z.device, dtype=torch.long)}
    scores = {}
    for i, sign in enumerate(p.SIGNS):
        state = g.plane.states(d, variants[:, i])
        scores[sign] = g.base.output(lm, head, state[:, None], last)
    out[key] = {"geometry": geometry.tolist(), "scores": scores}


def observe(lm, head, out, extra, mode, key, d, here, peer, w, x, z):
    measure(lm, head, out, mode + "." + key, d, z)
    if mode != "insert" or key != "both":
        return
    prior.alternatives(lm, head, extra, mode, key, d, here, peer, w, x, z)
    for k in ("linear", "peer"):
        updated = x.clone()
        updated[:, 241] = torch.tensor(
            extra[k]["value"], device=x.device, dtype=x.dtype
        )
        measure(lm, head, out, k, d, g.edit.project(updated, w))


def run(dest, packed, source, folder, job):
    path = dest / f"perp-{job}.json"
    old = p.ROOT / f"pivot-391/bilinear-{job}.json"
    ref = preflight.read(old)
    check(
        dest.name == "pivot-392"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-perp-inputs.json") == p.spec(),
        "manifest",
    )
    check(ref["job"] == job and ref["spec"] == p.prev.spec(), "source")

    def prompts(tok):
        seq = [
            p.prev.prev.encode(tok, words, label) for words, label in p.prev.layout(job)
        ]
        check(lab_plan.digest(seq) == ref["tokens"], "tokens")
        return seq

    def callback(layer, lm, head, i, t):
        if i != 39:
            g.step(layer, lm, head, i, t)
            return
        out, extra = {}, {}
        g.step(
            layer,
            lm,
            head,
            i,
            t,
            observers={"h5": partial(observe, lm, head, out, extra)},
        )
        t["out"].update(extra=extra, controls=out)

    out = g.port.compute(packed, source, job, callback, prompts=prompts)
    check(
        all(
            out[k] == ref[k]
            for k in (
                "weights",
                "job",
                "permutation_layers",
                "source",
                "tokens",
                "undo_layers",
            )
        ),
        "same execution",
    )
    for row, origin in zip(out["rows"], ref["rows"], strict=True):
        check(
            all(row.pop(k) == origin[k] for k in ("arms", "geometry", "extra")),
            "unchanged comparisons",
        )
        check(set(row["controls"]) == set(p.KEYS), "controls")
    out.update(spec=p.spec(), prior=g.port.capture.file_hash(old))
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
