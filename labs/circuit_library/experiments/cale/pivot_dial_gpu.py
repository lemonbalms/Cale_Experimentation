"""Specify, suppress or reverse one scalar without a target cue or paired state."""

import hashlib
import json
import time

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_dial as p
from experiments.cale import pivot_native_gpu as base
from experiments.cale import pivot_path_gpu as edit
from experiments.cale.causal_stats import check

I = p.I


def windows(v, e):
    return v[:, e - 8 : e]


def basis(h, e):
    blocks = h.unflatten(0, (8, 2))
    check(blocks.equal(blocks[0].expand_as(blocks)), "anchor drift")
    pair = windows(blocks[0], e).contiguous()
    digest = hashlib.sha256(pair.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    left, right = pair.double()
    d = right - left
    center = (left + right) / 2
    energy = d.flatten(1).square().sum(1)
    check((energy > 0).all().item(), "zero vector")
    return (center, d), {
        "sha256": digest,
        "shape": list(pair.shape),
        "energy": energy.tolist(),
    }


def interventions(values, axis):
    # The first dimension is only a batch. No row, index or cue label is used by another.
    center, d = axis
    x = values.double()
    size = (len(x),) + (1,) * (x.ndim - 1)
    dot = ((x - center) * d).flatten(2).sum(2)
    a = dot.sum(1) / d.square().sum()
    displacement = a.view(size) * d
    orthogonal = edit.rotate(displacement)
    site = (dot / d.flatten(1).square().sum(1)).reshape(
        len(x), 8, *([1] * (x.ndim - 2))
    )
    cue = torch.arange(8, device=x.device).view(1, 8, *([1] * (x.ndim - 2))) == 0
    erased = (x - displacement).to(values.dtype)
    removed = x - erased.double()
    restore = (erased.double() + removed).to(values.dtype)
    check(restore.equal(values) and torch.isfinite(a).all().item(), "reinsert")
    changes = {
        "mirror": -2 * displacement,
        "rot+": 2 * orthogonal,
        "rot-": -2 * orthogonal,
        "half+": orthogonal,
        "half-": -orthogonal,
        "first": -displacement - 0.5 * d,
        "last": -displacement + 0.5 * d,
        "sites": -2 * site * d,
        "bridge": -2 * displacement * (~cue),
        "cue": -2 * displacement * cue,
    }
    result = {name: (x + dx).to(values.dtype) for name, dx in changes.items()}
    result.update(erase=erased, restore=restore)
    return result, a


def boundary(h, i, e, axis):
    v = h.unflatten(0, (len(I), 4))
    if i <= 15:
        check(v.equal(v[0].expand_as(v)), "initial mismatch")
    coeff = None
    if i == 15:
        z = v[:, :, e - 8 : e]
        changes, coeff = interventions(z[0], axis)
        z[I["swap"]] = z[0].view(2, 2, *z.shape[2:]).flip(1).flatten(0, 1)
        for k, val in changes.items():
            z[I[k]] = val
        for key in ("post19", "post27"):
            z[I[key]] = z[I["mirror"]]
    for t in (19, 27):
        branch = v[I["post" + str(t)]]
        if i <= t:
            check(branch.equal(v[I["mirror"]]), "before cut")
            if i == t:
                branch[:, :e] = v[0, :, :e]
    check(v[0].equal(v[I["restore"]]), "restore")
    return coeff


@torch.inference_mode()
def main(dest, packed, source, folder, job):
    t = time.monotonic()
    path = dest / f"dial-{job}.json"
    check(not path.exists(), "duplicate")
    lm, head, tok = base.run.load(packed)
    anchor, seqs, meta = p.prepare(tok)
    check(meta == p.inputs(), "input")
    probe = base.run.batch(lm, anchor * 8)
    calib = probe.pop("initial")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    batches = [
        (base.run.batch(lm, seq[w] * len(I)), m["start"][0])
        for seq, m, items in zip(seqs, meta["meta"], p.panels(), strict=True)
        for w in items[job::3]
    ]
    check(
        len(lm.layers) == 40
        and len(batches) == 64
        and all(b["x"].shape == (64, e + 18) for b, e in batches),
        "shape",
    )
    state = [b.pop("initial") for b, e in batches]
    check(sum(h.nbytes for h in state) < 10 * 2**30, "host")
    scores = []
    axes = []
    axis = None
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        if i <= 15:
            calib = st.forward(layer, probe, calib)
            if i == 15:
                axis, evidence = basis(calib, meta["base"]["start"][0])
                del calib
        for j, (b, e) in enumerate(batches):
            h = st.forward(layer, b, state[j])
            a = boundary(h, i, e, axis)
            if i == 15:
                axes.append(a.tolist())
            state[j] = h.cpu()
            if i == 39:
                rec = base.run.output(lm, head, h, b)
                k = 4 * I["restore"]
                check(all(u[:4] == u[k : k + 4] for u in rec.values()), "output replay")
                scores.append(rec)
            del h
        st.release(layer)
        st.progress(i, t)
    record = {
        **p.metadata(job),
        "scores": scores,
        "basis": evidence,
        "coordinates": axes,
        "replay": 40,
    }
    full.atomic(path, json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    main(**vars(base.cli().parse_args()))
