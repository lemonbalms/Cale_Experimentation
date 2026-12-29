"""Intervene on one 896-coordinate preprojection signal. Keep calibration private."""

import hashlib
import json
import time

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_block_gpu as block
from experiments.cale import pivot_message as p
from experiments.cale.causal_stats import check

engine = block.engine
I = p.I


def freeze(path, delta):
    check(not path.exists() and delta.shape == (2, 7, 128), "calibration")
    a = (delta[0].double() - delta[1].double()) / 2
    check(a.isfinite().all() and a.square().sum() > 0, "nonzero axis")
    save_file({"direction": a.cpu().contiguous()}, path)
    data = load_file(path)
    check(set(data) == {"direction"} and data["direction"].equal(a.cpu()), "axis drift")
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "norm": a.norm().item(),
        "axis": data["direction"].to(delta.device),
    }


def changes(base, delta, axis):
    check(
        base.shape == (2, 7, 128)
        and delta.shape == base.shape
        and axis.shape == (7, 128),
        "message shape",
    )
    signed = torch.stack((axis, -axis))
    norm = axis.square().sum()
    scale = (delta * signed).sum((-2, -1)) / norm
    proj = scale[:, None, None] * signed
    residual = delta - proj
    center = signed.mean(1, keepdim=True).expand_as(signed)
    final = torch.zeros_like(signed)
    final[:, -1] = signed[:, -1]
    increments = (
        delta,
        proj,
        residual,
        proj + residual,
        signed,
        -signed,
        None,
        None,
        0.5 * signed,
        1.5 * signed,
        2 * signed,
        center,
        signed - center,
        signed.flip(1),
        final,
        signed - final,
        signed,
        -signed,
        None,
        None,
        2 * signed,
        -2 * signed,
        None,
        None,
    )
    lengths = delta.square().sum((-2, -1)).sqrt()
    cos = scale * norm.sqrt() / lengths.clamp_min(1e-20)
    measures = torch.stack((lengths, cos, scale), 1)
    return increments, measures


def step(layer, b, h, e, stored, private, checks, calibrate):
    mod = layer.linear_attn
    proj = mod.out_proj
    saved = []
    calls = []

    def capture(module, args):
        check(len(args) == 1 and len(saved) < 2, "preprojection")
        if not saved:
            saved.append(args[0])
            return None
        data = saved[0].clone()
        v = engine.pack(data)[:, :, e + 11 :, block.SL]
        alternate = engine.pack(args[0])[8, :, e + 11 :, block.SL]
        base = v[5].double()
        delta = alternate.double() - base
        check(
            v[8:24].equal(v[5].expand_as(v[8:24]))
            and v[24:].equal(v[0].expand_as(v[24:])),
            "backgrounds",
        )
        if calibrate:
            check(not stored, "second calibration")
            stored.update(freeze(private, delta))
        edits, metric = changes(base, delta, stored["axis"])
        for j, q in enumerate(edits, 8):
            if q is not None:
                original = base if j < 24 else v[0].double()
                v[j] = (original + q).to(v.dtype)
        check(v[8].equal(alternate) and v[11].equal(v[8]), "preprojection sum")
        saved.append(metric)
        return (data,)

    def apply(module, args, kw, raw):
        check(
            not calls and len(saved) == 1 and kw.get("cache") is None, "attention calls"
        )
        calls.append(1)
        z = engine.pack(args[0]).clone()
        z[8, :, e - 8 : e] = z[1, :, e - 8 : e]
        alt = module.forward(z.flatten(0, 1), *args[1:], **kw)
        check(
            len(saved) == 2
            and raw[:16].equal(alt[:16])
            and raw[:, : e + 11].equal(alt[:, : e + 11]),
            "unintended changes",
        )
        y = engine.pack(alt).clone()
        metrics = []
        for bg, ref, j in p.ROT:
            check(
                y[j : j + 2].equal(y[bg].expand_as(y[j : j + 2])), "rotation background"
            )
            values, a = block.rotated(y[bg, :, e + 11 :], y[ref, :, e + 11 :])
            y[j : j + 2, :, e + 11 :] = torch.stack(values[1:])
            metrics.append(a)
        if not calibrate:
            checks.append(
                {
                    "alignment": saved[1].cpu().tolist(),
                    "controls": torch.stack(metrics).cpu().tolist(),
                }
            )
        return y.flatten(0, 1)

    pre = proj.register_forward_pre_hook(capture)
    hook = mod.register_forward_hook(apply, with_kwargs=True)
    try:
        result = st.forward(layer, b, h)
        check(calls == [1] and len(saved) == 2, "count")
        return result
    finally:
        pre.remove()
        hook.remove()


def boundary(h, e, i):
    v = engine.pack(h)
    if i <= 15:
        check(v.equal(v[0].expand_as(v)), "paired")
    h[:16] = engine.anchor.mix(h[:16], i, e)
    if i == 15:
        v[8:24] = v[1, None]
    if i == 19:
        v[8:24, :, :e] = v[0, None, :, :e]
    if i < 24:
        check(
            v[8:24].equal(v[5].expand_as(v[8:24]))
            and v[24:].equal(v[0].expand_as(v[24:])),
            "premature edit",
        )
    for a, k in p.REPLAYS:
        check(v[I[a]].equal(v[I[k]]), "rejoin")
    return h


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    start = time.monotonic()
    path = dest / f"message-{job}.json"
    check(not path.exists() and len(I) == 32, "edition")
    lm, head, tok = engine.base.run.load(packed)
    check(p.CALIBRATE == p.timing.f.prior.dial.TASK.DONOR, "calibration list")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    private = folder / f"private-message-{job}.safetensors"
    check(not private.exists(), "existing private file")
    stored = {}
    checks = []
    seqs, meta = p.prepare(tok)
    check(meta == p.inputs(), "token identity")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    batches = []
    state = []
    for seq, m, words in zip(
        seqs,
        meta["meta"],
        [words for words in p.panels() for _ in p.timing.PROMPTS],
        strict=True,
    ):
        for w in ([p.CALIBRATE] if not batches else []) + words[job::3]:
            b = engine.base.run.batch(lm, seq[w] * 32)
            state.append(b.pop("initial").cpu())
            e = m["start"][0]
            check(b["x"].shape == (64, e + 18), "unpadded")
            batches.append((b, e))
    check(
        len(state) == 129
        and len(lm.layers) == 40
        and sum(z.nbytes for z in state) < 10 * 2**30,
        "budget",
    )
    scores = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for j, (b, e) in enumerate(batches):
            if j == 0 and i > 24:
                continue
            if i == 24:
                h = step(layer, b, state[j], e, stored, private, checks, j == 0)
            else:
                h = st.forward(layer, b, state[j])
            h = boundary(h, e, i)
            state[j] = h.cpu()
            if i == 39:
                rec = engine.base.run.output(lm, head, h, b)
                for a, t in p.REPLAYS:
                    check(
                        all(
                            u[2 * I[a] : 2 * I[a] + 2] == u[2 * I[t] : 2 * I[t] + 2]
                            for u in rec.values()
                        ),
                        "logit replay",
                    )
                scores.append(rec)
            del h
        st.release(layer)
        st.progress(i, start)
    result = {
        **p.metadata(job),
        "scores": scores,
        "hooks": 1,
        "artifact": {k: v for k, v in stored.items() if k != "axis"},
        "angles": checks,
        "recovery": 16,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(**vars(engine.base.cli().parse_args()))
