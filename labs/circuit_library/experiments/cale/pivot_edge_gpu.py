"""Recompute attention after editing only pre-list reads. Keep native recipient queries."""

import json
import time

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_edge as p
from experiments.cale import pivot_joint_gpu as anchor
from experiments.cale import pivot_native_gpu as base
from experiments.cale.causal_stats import check

I = p.I
MIRRORS = (("clean", "undo"), ("add.all", "post27"), ("block.all", "post19"))


def pack(h):
    check(len(h) == 2 * len(I), "arm layout")
    return h.unflatten(0, (len(I), 2))


def active(i):
    for tag, (l, r, a, b, layers) in p.ROUTES.items():
        if i in layers:
            yield (I["add." + tag], I["prefix"], l, r, a, b)
            yield (I["block." + tag], I["clean"], l, r, a, b)


def hybrid(h, e, i):
    before = pack(h)
    after = before.clone()
    for dst, donor, l, r, a, b in active(i):
        after[dst, :, e + l : e + r] = before[donor, :, e + l : e + r]
    check(after[:, :, e:].equal(before[:, :, e:]), "recipient query changed")
    return after.flatten(0, 1)


def receive(y, fresh, e, i):
    z = pack(y).clone()
    right = pack(fresh)
    check(z[:8].equal(right[:8]), "unmodified rerun")
    for dst, donor, l, r, a, b in active(i):
        z[dst, :, e + a : e + b] = right[dst, :, e + a : e + b]
    return z.flatten(0, 1)


def step(layer, b, h, e, i):
    if i not in p.r.LAYERS:
        return st.forward(layer, b, h)
    linear = layer.layer_type == "linear_attention"
    check(linear == (i in p.LINEAR), "layer type")
    target = layer.linear_attn if linear else layer.self_attn
    calls = []

    def hook(module, args, kwargs, result):
        check(
            kwargs.get("cache") is None and not calls, "unexpected cache or recursion"
        )
        calls.append(i)
        edited = hybrid(args[0], e, i)
        rerun = module.forward(edited, *args[1:], **kwargs)
        if isinstance(result, tuple):
            return (receive(result[0], rerun[0], e, i), *result[1:])
        return receive(result, rerun, e, i)

    handle = target.register_forward_hook(hook, with_kwargs=True)
    try:
        y = st.forward(layer, b, h)
        check(calls == [i], "invocations")
        return y
    finally:
        handle.remove()


def boundary(h, e, i):
    v = pack(h)
    if i <= 15:
        check(v.equal(v[0].expand_as(v)), "pre-intervention mismatch")
    h[:16] = anchor.mix(h[:16], i, e)
    if i == 15:
        v[8:] = v[I["prefix"]].unsqueeze(0)
    if 15 <= i <= 19:
        check(v[8:].equal(v[I["prefix"]].expand_as(v[8:])), "premature change")
    if i == 19:
        v[8::2, :, :e] = v[0, None, :, :e]
    if i == 27:
        v[8:, :, :e] = v[0, None, :, :e]
    if 19 <= i < 27:
        for j, k in (("add.all", "prefix"), ("block.all", "post19")):
            check(v[I[j], :, e:].equal(v[I[k], :, e:]), "post-list reconstruction")
        check(v[0, :, : e - 8].equal(v[1, :, : e - 8]), "unrelated prefix changed")
    if i >= 27:
        for j, k in MIRRORS:
            check(v[I[j]].equal(v[I[k]]), "state recovery")
    return h


@torch.inference_mode()
def main(dest, packed, source, folder, job):
    start = time.monotonic()
    path = dest / f"edge-{job}.json"
    check(not path.exists(), "duplicate")
    lm, head, tok = base.run.load(packed)
    seqs, meta = p.prepare(tok)
    check(meta == p.inputs(), "inputs")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    batches = [
        (base.run.batch(lm, seq[w] * len(I)), m["start"][0])
        for seq, m, items in zip(seqs, meta["meta"], p.panels(), strict=True)
        for w in items[job::3]
    ]
    state = [b.pop("initial") for b, e in batches]
    check(
        len(lm.layers) == 40
        and len(batches) == 64
        and sum(h.nbytes for h in state) < 10 * 2**30,
        "budget",
    )
    scores = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for j, (b, e) in enumerate(batches):
            h = boundary(step(layer, b, state[j], e, i), e, i)
            state[j] = h.cpu()
            if i == 39:
                rec = base.run.output(lm, head, h, b)
                for a, t in MIRRORS:
                    check(
                        all(
                            s[2 * I[a] : 2 * I[a] + 2] == s[2 * I[t] : 2 * I[t] + 2]
                            for s in rec.values()
                        ),
                        "score recovery",
                    )
                scores.append(rec)
            del h
        st.release(layer)
        st.progress(i, start)
    result = {
        **p.metadata(job),
        "scores": scores,
        "hooks": 8,
        "paired": 8,
        "recovery": 13,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main(**vars(base.cli().parse_args()))
