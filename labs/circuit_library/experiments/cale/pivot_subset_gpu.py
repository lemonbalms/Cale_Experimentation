"""Evaluate preprojection paths with exact reconstruction from postprojection reruns."""

import json
import time

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_headscan_gpu as discovery
from experiments.cale import pivot_subset as p
from experiments.cale.causal_stats import check

engine = discovery.engine
I = p.I
ACTIVE = (9, 11, 13, 15, 17, 19, 21, 23, 31)


def layout(fixed, i, device):
    n = p.scan.HEADS[i]
    take = torch.zeros(32, 18, n, dtype=torch.bool)
    for key in p.NAMES:
        ids = p.heads(fixed, i, key)
        if ids:
            j = I[f"{key}.add"]
            take[j : j + 2, 11:, list(ids)] = True
    take[22:24, list(p.p.SITES["seps"])] = True
    take[24:27, 11:] = True
    take[27, :11] = True
    take[28:] = True
    donors = list(range(8)) + [int(j not in ACTIVE) for j in range(8, 32)]
    donors[24:26] = [2, 3]
    return torch.tensor(donors, device=device), take.to(device)


def columns(before, alt, e, mask):
    n = mask.shape[2]
    check(
        before.shape == alt.shape == (64, e + 18, 4096) and mask.shape == (32, 18, n),
        "projection size",
    )
    old, new = (
        engine.pack(v)[:, :, e:].unflatten(-1, (n, 4096 // n)) for v in (before, alt)
    )
    check(old[:8].equal(new[:8]), "untouched projection")
    z = before.clone()
    z[:, e:] = torch.where(mask[:, None, :, :, None], new, old).reshape(64, 18, 4096)
    return z


def step(layer, b, h, e, i, config):
    if i not in p.scan.LAYERS:
        return st.forward(layer, b, h)
    target, proj = discovery.attention(layer, i)
    donors, take = config[i]
    saved = []
    calls = []

    def capture(module, args):
        check(len(args) == 1 and len(saved) < 2, "preprojection inputs")
        if not saved:
            saved.append(args[0])
            return None
        mixed = columns(saved[0], args[0], e, take)
        saved.append(None)
        return (mixed,)

    def replace(module, args, kw, raw):
        check(
            not calls and len(saved) == 1 and kw.get("cache") is None, "attention calls"
        )
        calls.append(i)
        fresh = module.forward(discovery.g.hybrid(args[0], e, donors), *args[1:], **kw)
        before, after = (raw[0], fresh[0]) if isinstance(raw, tuple) else (raw, fresh)
        check(
            before[:16].equal(after[:16]) and before[:, :e].equal(after[:, :e]),
            "unexpected prefix change",
        )
        # Reference 30/31 receives a full alternate projection, spliced only at the tail.
        after = after.clone()
        after[60:, : e + 11] = before[60:, : e + 11]
        check(after[16:20].equal(after[60:]), "independent output replay")
        return (after, *raw[1:]) if isinstance(raw, tuple) else after

    a = proj.register_forward_pre_hook(capture)
    t = target.register_forward_hook(replace, with_kwargs=True)
    try:
        y = st.forward(layer, b, h)
        check(calls == [i] and len(saved) == 2, "projection count")
        return y
    finally:
        a.remove()
        t.remove()


def boundary(h, e, i):
    v = engine.pack(h)
    if i <= 15:
        check(v.equal(v[0].expand_as(v)), "unmatched")
    h[:16] = engine.anchor.mix(h[:16], i, e)
    if i == 15:
        v[8:26] = v[1, None]
        v[29:] = v[1, None]
    if 15 <= i <= 19:
        for z, k in ((v[8:26], 1), (v[26:29], 0), (v[29:], 1)):
            check(z.equal(v[k].expand_as(z)), "early history")
    if i == 19:
        v[[j for j in range(8, 32) if j not in ACTIVE], :, :e] = v[0, None, :, :e]
    if 19 <= i <= 27:
        check(v[29, :, e:].equal(v[1, :, e:]), "full replay")
        check(v[8:10].equal(v[30:]), "independent states")
        check(
            v[8, :, :e].equal(v[0, :, :e]) and v[9, :, :e].equal(v[1, :, :e]),
            "reference prefix",
        )
    if i == 27:
        v[8:, :, :e] = v[0, None, :, :e]
    if i >= 27:
        for a, b in p.REPLAYS:
            check(v[I[a]].equal(v[I[b]]), "reconstruction")
    return h


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    start = time.monotonic()
    path = dest / f"subset-{job}.json"
    check(not path.exists() and len(I) == 32, "edition")
    lm, head, tok = engine.base.run.load(packed)
    result273 = preflight.read(p.ROOT / "pivot-headscan.json")
    fixed = p.selection(result273)
    config = {i: layout(fixed, i, "cuda") for i in p.scan.LAYERS}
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
        [words for words in p.panels() for _ in p.p.PROMPTS],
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
            h = boundary(step(layer, b, state[j], e, i, config), e, i)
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
        **p.metadata(job, result273),
        "scores": scores,
        "hooks": 8,
        "paired": 8,
        "recovery": 13,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(**vars(engine.base.cli().parse_args()))
