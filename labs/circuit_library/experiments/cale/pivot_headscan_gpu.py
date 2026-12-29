"""Message interventions within the inputs to Qwen4 attention output projections."""

import json
import time
from functools import lru_cache

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_headscan as p
from experiments.cale import pivot_timing_gpu as g
from experiments.cale.causal_stats import check

engine = g.engine


def attention(layer, i):
    linear = layer.layer_type == "linear_attention"
    check(linear == (p.HEADS[i] == 32), "head architecture")
    if linear:
        return layer.linear_attn, layer.linear_attn.out_proj
    return layer.self_attn, layer.self_attn.o_proj


def norms(layer, i):
    _, proj = attention(layer, i)
    n = p.HEADS[i]
    check(proj.weight.ndim == 2 and proj.weight.shape[1] == 4096, "weight width")
    return (
        proj.weight.detach()
        .float()
        .unflatten(1, (n, 4096 // n))
        .square()
        .sum((0, 2))
        .sqrt()
        .tolist()
    )


@lru_cache(maxsize=512)
def layout(n, groups, device):
    check(len(groups) == 11, "slots")
    take = torch.zeros((32, n), dtype=torch.bool)
    take[8:10] = True
    for j, ids in enumerate(groups):
        check(len(ids) == len(set(ids)) and all(0 <= h < n for h in ids), "head id")
        if ids:
            take[10 + 2 * j : 12 + 2 * j, list(ids)] = True
    donors = torch.tensor(list(range(8)) + [1, 0] * 12, device=device)
    return donors, take.to(device)


def columns(normal, changed, e, take, meter=None):
    n = take.shape[1]
    check(
        normal.shape == changed.shape == (64, e + 18, 4096) and take.shape == (32, n),
        "projection shape",
    )
    a, b = (
        engine.pack(v)[:, :, e + 11 :].unflatten(-1, (n, 4096 // n))
        for v in (normal, changed)
    )
    check(a[:8].equal(b[:8]), "unchanged column input")
    chosen = torch.where(take[:, None, None, :, None], b, a)
    if meter is not None:
        # Per-slot RMS^2 on both recipient backgrounds in the discovery direction.
        delta = chosen[10:, p.T].float() - a[10:, p.T].float()
        meter.add_(delta.square().sum((1, 2, 3)).view(11, 2) / (7 * (4096 // n)))
    mixed = normal.clone()
    mixed[:, e + 11 :] = chosen.reshape(64, 7, 4096)
    return mixed


def step(layer, b, h, e, i, groups, meter=None):
    target, proj = attention(layer, i)
    donors, take = layout(p.HEADS[i], groups, h.device if h.is_cuda else b["x"].device)
    saved = []
    calls = []

    def capture(module, args):
        check(len(args) == 1 and len(saved) < 2, "projection calls")
        if not saved:
            saved.append(args[0])
            return None
        mixed = columns(saved[0], args[0], e, take, meter)
        saved.append(None)
        return (mixed,)

    def replace(module, args, kw, raw):
        check(
            not calls and len(saved) == 1 and kw.get("cache") is None,
            "attention invocation",
        )
        calls.append(i)
        fresh = module.forward(g.hybrid(args[0], e, donors), *args[1:], **kw)
        before, after = (raw[0], fresh[0]) if isinstance(raw, tuple) else (raw, fresh)
        check(
            before[:16].equal(after[:16])
            and before[:, : e + 11].equal(after[:, : e + 11]),
            "unrequested change",
        )
        return fresh if not isinstance(raw, tuple) else (after, *raw[1:])

    a = proj.register_forward_pre_hook(capture)
    t = target.register_forward_hook(replace, with_kwargs=True)
    try:
        y = st.forward(layer, b, h)
        check(calls == [i] and len(saved) == 2, "two projections")
        return y
    finally:
        a.remove()
        t.remove()


def boundary(h, e, i, pairs):
    v = engine.pack(h)
    if i <= 15:
        check(v.equal(v[0].expand_as(v)), "identical histories")
    h[:16] = engine.anchor.mix(h[:16], i, e)
    if i == 15:
        v[8:] = v[1, None]
    if 15 <= i <= 19:
        check(v[8:].equal(v[1].expand_as(v[8:])), "early transfer")
    if i == 19:
        v[8::2, :, :e] = v[0, None, :, :e]
    if 19 <= i <= 27:
        for z, k in ((v[8::2, :, :e], 0), (v[9::2, :, :e], 1)):
            check(z.equal(v[k, :, :e].expand_as(z)), "prefix identity")
    if i == 27:
        v[8:, :, :e] = v[0, None, :, :e]
    for a, b in pairs:
        check(v[a].equal(v[b]), "treatment before specified layer")
    return h


def indices(block, i):
    return [(p.I[a], p.I[b]) for a, b in p.replay_pairs(block, i)]


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    start = time.monotonic()
    path = dest / f"headscan-{job}.json"
    check(not path.exists() and len(p.I) == 32, "edition")
    p.require_trigger(preflight.read(p.ROOT / "pivot-timing.json"))
    lm, head, tok = engine.base.run.load(packed)
    seqs, meta = p.f.prepare_for(tok, p.PLAN, (p.WORDS, p.WORDS))
    check(meta == p.inputs(), "tokens")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    batches = []
    state = []
    for j, w, block in p.tasks(job):
        batch = engine.base.run.batch(lm, seqs[j][w] * 32)
        state.append(batch.pop("initial").cpu())
        e = meta["meta"][j]["start"][0]
        check(batch["x"].shape == (64, e + 18), "unpadded")
        batches.append((batch, e, block))
    check(
        len(state) == 84
        and len(lm.layers) == 40
        and sum(h.nbytes for h in state) < 7 * 2**30,
        "budget",
    )
    energy = torch.zeros((len(state), 11, 2), device="cuda")
    weight = {}
    scores = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        if i in p.LAYERS:
            weight[str(i)] = norms(layer, i)
        for j, (b, e, block) in enumerate(batches):
            if i in p.LAYERS:
                h = step(layer, b, state[j], e, i, p.schedule(i, block), energy[j])
            else:
                h = st.forward(layer, b, state[j])
            pairs = indices(block, i)
            state[j] = boundary(h, e, i, pairs).cpu()
            if i == 39:
                rec = engine.base.run.output(lm, head, h, b)
                for a, t in pairs:
                    check(
                        all(
                            u[2 * a : 2 * a + 2] == u[2 * t : 2 * t + 2]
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
        "energy": energy.tolist(),
        "weight": weight,
        "hooks": 8,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(**vars(engine.base.cli().parse_args()))
