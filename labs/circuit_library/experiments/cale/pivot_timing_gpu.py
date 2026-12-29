"""Execute crossed temporal gates with identical post-list histories in both directions."""

import json
import time
from functools import lru_cache

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_factor_gpu as engine
from experiments.cale import pivot_timing as p
from experiments.cale.causal_stats import check

I = p.I


@lru_cache(maxsize=16)
def layout(early, device):
    donors = list(range(8))
    mask = torch.zeros(32, 18, dtype=torch.bool)
    for j, tag in enumerate(p.ARMS[8:], 8):
        name, sites = p.schedule(tag, 16 if early else 20)
        donors.append(I[name])
        if sites:
            mask[j, list(sites)] = True
    return torch.tensor(donors, device=device), mask.to(device)


def hybrid(h, e, donors):
    src = engine.pack(h)
    v = src.clone()
    v[:, :, e - 8 : e] = src[:, :, e - 8 : e].index_select(0, donors)
    check(v[:, :, e:].equal(src[:, :, e:]), "receiver queries")
    return v.flatten(0, 1)


def splice(out, rerun, e, active):
    src, other = map(engine.pack, (out, rerun))
    check(src.shape[2] == e + 18 and other[:8].equal(src[:8]), "unchanged rerun")
    z = src.clone()
    shape = (32, 1, 18) + (1,) * (src.ndim - 3)
    z[:, :, e:] = torch.where(active.view(shape), other[:, :, e:], src[:, :, e:])
    return z.flatten(0, 1)


def step(layer, b, h, e, i):
    if i not in p.STEPS:
        return st.forward(layer, b, h)
    linear = layer.layer_type == "linear_attention"
    check(linear == (i % 4 != 3), "layer type")
    target = layer.linear_attn if linear else layer.self_attn
    calls = []

    def hook(module, args, kwargs, result):
        check(
            not calls
            and kwargs.get("cache") is None
            and kwargs.get("past_key_values") is None,
            "cache or recursion",
        )
        calls.append(i)
        donors, mask = layout(i in p.EARLY, args[0].device)
        alt = module.forward(hybrid(args[0], e, donors), *args[1:], **kwargs)
        if isinstance(result, tuple):
            return (splice(result[0], alt[0], e, mask), *result[1:])
        return splice(result, alt, e, mask)

    handle = target.register_forward_hook(hook, with_kwargs=True)
    try:
        y = st.forward(layer, b, h)
        check(calls == [i], "hook count")
        return y
    finally:
        handle.remove()


def boundary(h, e, i):
    v = engine.pack(h)
    if i <= 15:
        check(v.equal(v[0].expand_as(v)), "unmatched copies")
    h[:16] = engine.anchor.mix(h[:16], i, e)
    if i == 15:
        v[9:24:2] = v[1, None]
    if 15 <= i <= 27:
        check(v[0, :, : e - 8].equal(v[1, :, : e - 8]), "earlier prefix")
        for group, k in ((v[8:24:2], 0), (v[9:24:2], 1), (v[24:], 0)):
            s = group[:, :, :e]
            check(s.equal(v[k, :, :e].expand_as(s)), "prefix drift")
        check(v[8:24:2, :, e:].equal(v[9:24:2, :, e:]), "two routes disagree")
        for name, ref in (
            ("send.000", "clean"),
            ("send.100", "post19"),
            ("send.111", "post27"),
        ):
            check(v[I[name], :, e:].equal(v[I[ref], :, e:]), "anchor drift")
        if i <= 19:
            for early in (0, 1):
                for j in (8 + 8 * early, 24 + 4 * early):
                    z = v[j : j + (8 if j < 24 else 4), :, e:]
                    check(z.equal(v[early, :, e:].expand_as(z)), "early interval")
    if i == 27:
        v[8:, :, :e] = v[0, None, :, :e]
    if i >= 27:
        for a, b in p.REPLAYS:
            check(v[I[a]].equal(v[I[b]]), "state replay")
    return h


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    start = time.monotonic()
    path = dest / f"timing-{job}.json"
    check(not path.exists() and len(I) == 32, "edition")
    lm, head, tok = engine.base.run.load(packed)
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
        [words for words in p.panels() for _ in p.PROMPTS],
        strict=True,
    ):
        for w in words[job::3]:
            b = engine.base.run.batch(lm, seq[w] * 32)
            state.append(b.pop("initial").cpu())
            e = m["start"][0]
            check(b["x"].shape == (64, e + 18), "unpadded")
            batches.append((b, e))
    check(
        len(state) == 128
        and len(lm.layers) == 40
        and sum(z.nbytes for z in state) < 10 * 2**30,
        "budget",
    )
    scores = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for j, (b, e) in enumerate(batches):
            h = boundary(step(layer, b, state[j], e, i), e, i)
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
        "hooks": 12,
        "paired": 12,
        "recovery": 13,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(**vars(engine.base.cli().parse_args()))
