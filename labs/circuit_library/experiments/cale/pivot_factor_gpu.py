"""Shared, exact 19/27 reconstruction for factorial Qwen4 attention interventions."""

import json
import time

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_factor as p
from experiments.cale import pivot_joint_gpu as anchor
from experiments.cale import pivot_native_gpu as base
from experiments.cale.causal_stats import check


def pack(h):
    check(len(h) == 64, "batch shape")
    return h.unflatten(0, (32, 2))


def layout(i, spec=p):
    for site, positions in spec.SITES.items():
        for kind, steps in spec.PATHS.items():
            if i in steps:
                for op, donor in (("add", 1), ("cut", 0)):
                    yield spec.I[f"{op}.{site}.{kind}"], donor, positions


def hybrid(x, e, paths):
    src = pack(x)
    v = src.clone()
    for j, donor, _ in paths:
        v[j, :, e - 8 : e] = src[donor, :, e - 8 : e]
    check(v[:, :, e:].equal(src[:, :, e:]), "query mismatch")
    return v.flatten(0, 1)


def merge(out, rerun, e, paths):
    dest = pack(out).clone()
    alt = pack(rerun)
    check(dest[:8].equal(alt[:8]), "unmodified rerun")
    for j, _, positions in paths:
        k = [e + v for v in positions]
        dest[j, :, k] = alt[j, :, k]
    return dest.flatten(0, 1)


def step(layer, b, h, e, i, spec=p):
    if i not in p.edge.r.LAYERS:
        return st.forward(layer, b, h)
    linear = layer.layer_type == "linear_attention"
    check(linear == (i in p.edge.LINEAR), "architecture")
    target = layer.linear_attn if linear else layer.self_attn
    paths = tuple(layout(i, spec))
    calls = []

    def hook(module, args, kw, raw):
        check(not calls and kw.get("cache") is None, "cache or recursion")
        calls.append(i)
        alt = module.forward(hybrid(args[0], e, paths), *args[1:], **kw)
        if isinstance(raw, tuple):
            return (merge(raw[0], alt[0], e, paths), *raw[1:])
        return merge(raw, alt, e, paths)

    handle = target.register_forward_hook(hook, with_kwargs=True)
    try:
        y = st.forward(layer, b, h)
        check(calls == [i], "hook count")
        return y
    finally:
        handle.remove()


def boundary(h, e, i, spec=p):
    v = pack(h)
    if i <= 15:
        check(v.equal(v[0].expand_as(v)), "unmatched copies")
    h[:16] = anchor.mix(h[:16], i, e)
    if i == 15:
        v[8:] = v[1, None]
    if 15 <= i <= 19:
        check(v[8:].equal(v[1].expand_as(v[8:])), "history")
    if i == 19:
        v[8::2, :, :e] = v[0, None, :, :e]
    if i == 27:
        v[8:, :, :e] = v[0, None, :, :e]
    if 19 <= i < 27:
        check(v[0, :, : e - 8].equal(v[1, :, : e - 8]), "pre-cue drift")
        for name, ref in spec.REPLAYS:
            k = "prefix" if ref == "post27" else ref
            check(v[spec.I[name], :, e:].equal(v[spec.I[k], :, e:]), "post-item replay")
    if i >= 27:
        for a, b in spec.REPLAYS:
            check(v[spec.I[a]].equal(v[spec.I[b]]), "state replay")
    return h


@torch.inference_mode()
def run(
    dest,
    packed,
    source,
    folder,
    job,
    *,
    spec=p,
    key="factor",
    forward=step,
    finish=boundary,
):
    start = time.monotonic()
    path = dest / f"{key}-{job}.json"
    check(not path.exists() and len(spec.I) == 32, "edition")
    check(
        all(s.startswith("add.") for s in spec.ARMS[8::2])
        and all(s.startswith("cut.") for s in spec.ARMS[9::2]),
        "order",
    )
    lm, head, tok = base.run.load(packed)
    groups = spec.panels()
    seqs, meta = p.prepare_for(tok, spec.PLAN, groups)
    check(meta == p.inputs_for(key, spec.PLAN, groups), "tokens")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    batches = [
        (base.run.batch(lm, seq[w] * 32), m["start"][0])
        for seq, m, words in zip(seqs, meta["meta"], groups, strict=True)
        for w in words[job::3]
    ]
    state = [b.pop("initial") for b, e in batches]
    check(
        len(lm.layers) == 40
        and len(state) == 64
        and sum(h.nbytes for h in state) < 10 * 2**30,
        "budget",
    )
    scores = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for j, (b, e) in enumerate(batches):
            h = finish(forward(layer, b, state[j], e, i, spec), e, i, spec)
            state[j] = h.cpu()
            if i == 39:
                rec = base.run.output(lm, head, h, b)
                for a, t in spec.REPLAYS:
                    check(
                        all(
                            u[2 * spec.I[a] : 2 * spec.I[a] + 2]
                            == u[2 * spec.I[t] : 2 * spec.I[t] + 2]
                            for u in rec.values()
                        ),
                        "logit replay",
                    )
                scores.append(rec)
            del h
        st.release(layer)
        st.progress(i, start)
    info = {
        **p.metadata_for(job, key, spec.PLAN, groups),
        "scores": scores,
        "hooks": 8,
        "paired": 8,
        "recovery": 13,
    }
    full.atomic(path, json.dumps(info, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(**vars(base.cli().parse_args()))
