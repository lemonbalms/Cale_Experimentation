"""Measure rank-one components of a causal lag, with no fitting on test rows."""

import hashlib
import json
import time
from contextlib import nullcontext
from functools import partial

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_axis as p
from experiments.cale import pivot_native_gpu as base
from experiments.cale import pivot_splice_gpu as edge
from experiments.cale.causal_stats import check

I = p.I


def pack(x):
    return x.unflatten(0, (16, 2, 2))


def dot(x, d):
    return (x * d).sum(-1)


def fit(kernel, kernels, start, y, run, *, bank):
    """The first-cue rows never enter the means. No gradient updates."""
    raw = run(kernel, y)
    without = run(kernels["lag1"], y)
    check(raw.equal(run(kernels["restore"], y)), "unrestored filter")
    w = (
        pack(raw)[:, :, :, start:, -2].float()
        - pack(without)[:, :, :, start:, -2].float()
    )
    avg = w[:, :, 1].mean(0)
    check(torch.isfinite(avg).all() and edge.length(avg[0] - avg[1]) > 0, "no contrast")
    bank.append(avg)
    return (raw,)


def directions(bank):
    check(len(bank) == 4, "calibration count")
    x = torch.stack(bank)
    a = x[:, 0] - x[:, 1]
    d = a / edge.length(a)[:, None]
    other = d.roll(-1, 0)
    other = other - dot(other, d)[:, None] * d
    check((edge.length(other) > 0.01).all(), "rank collapse")
    other = other / edge.length(other)[:, None]
    return d, other, dot(x, d[:, None, :])


def audit_fit(bank):
    d, other, c = directions(bank)
    return {
        "sha": hashlib.sha256(torch.stack(bank).cpu().numpy().tobytes()).hexdigest(),
        "means": c.tolist(),
        "cos": (d @ d.T).tolist(),
        "basis_error": float(dot(d, other).abs().max()),
    }


def intervene(kernel, kernels, start, y, run, *, basis, group, layer=None):
    """All edits use the current run's own pre-write state and change only V at -2."""

    def conv(k, z):
        return pack(run(k, z))

    d, other, means = (item[group] for item in basis)
    sign = d.new_tensor([1.0, -1.0])[:, None]
    z = pack(y)
    raw = conv(kernel, y)
    no = conv(kernels["lag1"], y)
    # Copy only the other last character's -3 prefilter V at identical cue.
    src = z.clone()
    src[:, :, :, start:, -3] = z[0, :, :, start:, -3].flip(0)
    src = src.flatten(0, 2)
    check(no[..., -2].equal(conv(kernels["lag1"], src)[..., -2]), "lag deletion")
    dest = (slice(None), slice(None), slice(None), slice(start, None), -2)
    x = raw[dest]
    yswap = conv(kernel, src)[dest].contiguous()
    w = x.float() - no[dest].float()
    delta = yswap.float() - x.float()
    projection = dot(delta, d)[..., None] * d
    midpoint = means.mean()
    coordinate = dot(w, d) - midpoint
    erase = x.float() - coordinate[..., None] * d
    half = (means[:, None] - midpoint)[..., None] * d

    out = raw.clone()
    v = out[dest]
    v[I["only"]] = x[I["only"]].float() + projection[I["only"]]
    v[I["minus"]] = yswap[I["minus"]].float() - projection[I["minus"]]
    v[I["erase"]] = erase[I["erase"]]
    v[I["preset"]] = erase[I["preset"]] - half
    v[I["refill"]] = erase[I["refill"]] + half
    # Reassemble the full change before rounding. Restore a second erased
    # stream from the checkpoint filter, including its own rounding residual.
    i = I["full"]
    remainder = delta[i] - projection[i]
    check(
        torch.allclose(remainder + projection[i], delta[i], rtol=1e-6, atol=1e-6),
        "decomposition",
    )
    restored = conv(kernels["restore"], src)[dest][i]
    check(restored.equal(yswap[i]), "full restoration")
    v[i] = restored
    undo = I["undo"]
    v[undo] = erase[undo]
    applied = edge.length(v[undo].float() - x[undo].float())
    v[undo] = conv(kernels["restore"], y)[dest][undo]
    check(out[undo].equal(raw[0]), "erasure restoration")

    # Treatments and controls share a realized dose per role, cue and layer.
    ix = [I[k] for k in p.TREAT]
    targets = (
        v[ix].float()
        - torch.stack([x[ix[0]], yswap[ix[1]], x[ix[2]], x[ix[3]]]).float()
    )
    controls = [I[k + "." + t] for k in p.TREAT for t in ("rotate", "other")]
    origins = torch.stack([yswap[k] if k in controls[2:4] else x[k] for k in controls])
    axes = torch.stack([edge.rotate(d), other]).repeat(4, 1)
    goal = targets.repeat_interleave(2, dim=0)
    polar = torch.where(dot(goal, d) < 0, -1.0, 1.0)
    direction = axes[:, None, None, :] * polar[..., None]
    fixed, _ = edge.match(origins, direction, goal)
    v[controls] = fixed
    diff = fixed.float() - origins.float()
    measures = torch.stack(
        (
            edge.length(goal),
            edge.length(diff),
            dot(diff, d).abs(),
            edge.length(origins.float()),
        ),
        dim=-1,
    )
    stats = torch.stack(
        (
            sign * coordinate[0],
            edge.length(w[0]),
            edge.length(delta[0]),
            -sign * dot(delta[0], d),
            applied,
            edge.length(v[I["minus"]].float() - x[I["minus"]].float()),
        ),
        dim=-1,
    )
    check(
        out[0].equal(raw[0])
        and out[..., :start, :].equal(raw[..., :start, :])
        and out[..., :-2].equal(raw[..., :-2])
        and out[..., -1].equal(raw[..., -1]),
        "off-site change",
    )
    return out.flatten(0, 2), stats, measures


def validate(h):
    z = pack(h)
    check(
        z[:, :, :, :-2].equal(z[:1, :, :, :-2].expand_as(z[:, :, :, :-2])),
        "upstream drift",
    )
    check(z[I["undo"]].equal(z[0]), "downstream mismatch")


@torch.inference_mode()
def run(
    dest,
    packed,
    source,
    folder,
    job,
    *,
    study=p,
    edit=intervene,
    key="axis",
    step=None,
    recorder=None,
):
    check(
        study.LAYERS == p.LAYERS
        and len(study.PAIRS) == 4
        and len(study.ARMS) == 16
        and study.ARMS[0] == "clean"
        and study.I["undo"] == 15,
        "study layout",
    )
    clock = time.monotonic()
    file = dest / f"{key}-{job}.json"
    check(not file.exists(), "refuse overwrite")
    lm, head, tok = base.run.load(packed)
    seqs, meta = study.inputs(tok)
    check(meta == study.frozen() and len(lm.layers) == 40, "native inputs")
    at = meta["meta"]["start"]
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    receive = partial(edge.receive, source=source, index=index, cache={})
    spec = study.metadata(job)
    blocks = []
    for panel in [study.samples()[0], *spec["pairs"]]:
        for k in range(0, len(panel), 16):
            seq = [r for pair in panel[k : k + 16] for word in pair for r in seqs[word]]
            check(
                len(set(map(tuple, seq))) == 64 and len(set(map(len, seq))) == 1,
                "native batch",
            )
            b = base.run.batch(lm, seq)
            blocks.append([b, b.pop("initial").cpu()])
    trials = []
    scores = []
    natural = []
    audit = {"reads": []}
    cal = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        bank = []
        for k, entry in enumerate(blocks):
            b, h = entry
            if i in p.LAYERS and k < 4:
                with recorder.observe(i, layer, bank) if recorder else nullcontext():
                    nxt = receive(
                        layer,
                        b,
                        h,
                        at,
                        i,
                        None,
                        audit,
                        intervention=partial(fit, bank=bank),
                    )
            else:
                nxt = st.forward(layer, b, h)
            if i == 39:
                natural.append(base.run.output(lm, head, nxt, b))
            entry[1] = nxt.cpu()
            del nxt
        if i == 31:
            for k, (b, h) in enumerate(blocks[4:]):
                for j in range(16):
                    seq = b["x"][4 * j : 4 * j + 4].cpu().tolist() * 16
                    trial = base.run.batch(lm, seq)
                    del trial["initial"]
                    seed = h[4 * j : 4 * j + 4].repeat((16,) + (1,) * (h.ndim - 1))
                    trials.append([trial, seed, 2 * (k % 2) + j // 8, {"reads": []}])
            check(
                len(trials) == 64 and sum(t[1].nbytes for t in trials) < 8 * 2**30,
                "layout",
            )
        if i in p.LAYERS:
            cal.append(audit_fit(bank))
            basis = directions(bank)
            if recorder:
                recorder.freeze(i, layer, source, index, cal[-1])
        if i >= 32:
            for item in trials:
                b, h, group, row = item
                if step is not None:
                    nxt = step(
                        study, lm, head, layer, b, h, group, row, i, at, receive, basis
                    )
                elif i in p.LAYERS:
                    nxt = receive(
                        layer,
                        b,
                        h,
                        at,
                        i,
                        None,
                        row,
                        intervention=partial(edit, basis=basis, group=group, layer=i),
                    )
                else:
                    nxt = st.forward(layer, b, h)
                validate(nxt)
                item[1] = nxt.cpu()
                if i == 39:
                    result = base.run.output(lm, head, nxt, b)
                    check(all(v[:4] == v[-4:] for v in result.values()), "score repair")
                    scores.append({"scores": result, "group": group, **row})
                del nxt
        st.release(layer)
        st.progress(i, clock)
    check(
        len(scores) == 64
        and len(natural) == 8
        and audit.pop("reads") == [[i] for i in p.LAYERS for _ in p.PAIRS],
        "audit",
    )
    full.atomic(
        file,
        json.dumps(
            spec | audit | {"scores": scores, "natural": natural, "fit": cal},
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n",
    )
    print("done", job, round(time.monotonic() - clock, 2), flush=True)


if __name__ == "__main__":
    run(**vars(base.cli().parse_args()))
