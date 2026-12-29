"""Separate two receiving sites, the dominant coordinate, and one output weight column."""

import hashlib
import json
import time

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_block_gpu as block
from experiments.cale import pivot_projection as bank
from experiments.cale import pivot_sites as p
from experiments.cale.causal_stats import check

engine = block.engine
I = p.I


def select(d, w):
    check(d.shape == (7, 128) and w.shape == (2048, 128), "width")
    l = d.square().sum(1)
    c = d.square().sum(0)
    lengths = w.double().norm(dim=0)
    ids = c.argsort(descending=True)
    check(
        tuple(sorted(l.argsort(descending=True)[:2].tolist())) == p.LINES
        and ids[:2].tolist() == [p.TOP, p.NEXT],
        "energy ordering",
    )
    check(
        (lengths - lengths[p.TOP]).abs().argsort()[:2].tolist() == [p.TOP, p.NEAR],
        "matched norm",
    )
    u, s, v = torch.linalg.svd(d.double(), full_matrices=False)
    check(s[0] > s[1], "top mode")
    return (u[:, :1] * s[:1]) @ v[:1]


def artifacts(weight, folder, job):
    sha = p.spectrum()
    src = folder / f"private-message-{job}.safetensors"
    check(
        hashlib.sha256(src.read_bytes()).hexdigest() == sha["direction_sha256"], "axis"
    )
    d = load_file(src)["direction"]
    w = load_file(folder / "private-columns.safetensors")["3"]
    check(
        bank.fingerprint(w) == sha["weight_sha256"]
        and bank.fingerprint(weight) == p.prior.previous.prev.projection()["sha256"],
        "checkpoint",
    )
    check(w.equal(weight[:, block.SL].cpu()), "columns")
    r = select(d, w)
    z = {}
    for name, k in (("zero", p.TOP), ("near", p.NEAR), ("next", p.NEXT)):
        a = weight.clone()
        a[:, 384 + k] = 0
        z[name] = a
    a = z["zero"].clone()
    a[:, 384 + p.TOP] = w[:, p.TOP].to(weight.device)
    check(a.equal(weight), "reload")
    return z | {"reload": a, "axis": d.to(weight.device), "rank": r.to(weight.device)}


def edits(delta, axis, rank):
    signed = torch.stack((axis, -axis))
    u = torch.stack((rank, -rank))
    pos = torch.zeros_like(delta, dtype=torch.bool)
    pos[:, list(p.LINES)] = True
    ch = torch.zeros_like(pos)
    ch[:, :, p.TOP] = True
    return (
        delta,
        delta * pos,
        delta * ~pos,
        delta * ch,
        delta * ~ch,
        delta * (ch & pos),
        delta * ~(ch & pos),
        u,
        signed - u,
        signed,
        signed * pos,
        signed * ch,
        signed * (ch & pos),
    )


def compare(data, alt, stored, e):
    y = engine.pack(alt).clone()

    def project(tag):
        return engine.pack(torch.nn.functional.linear(data, stored[tag]))

    full = project("reload")
    blank = project("zero")
    check(
        full.equal(y)
        and y[24:30].equal(y[8].expand_as(y[24:30]))
        and y[30].equal(y[0])
        and y[31].equal(y[7]),
        "equal recipients",
    )
    y[24:] = blank[24:]
    y[25] = project("near")[25]
    y[26] = project("next")[26]
    y[27] = full[27]
    a = [e + 11 + i for i in p.LINES]
    b = [e + 11 + i for i in p.MOVED]
    y[28][:, a] = full[28][:, a]
    y[29] = full[29]
    y[29][:, a] = blank[29][:, a]
    base = y[5]
    check(y[21:24].equal(base.expand_as(y[21:24])), "controls")
    values, stats = block.rotated(base[:, a], y[9][:, a])
    y[22][:, a] = values[1]
    y[23][:, a] = values[2]
    delta = y[9][:, a].float() - base[:, a].float()
    y[21][:, b] = (base[:, b].float() + delta).to(y.dtype)
    moved = y[21][:, b].float() - base[:, b].float()
    norm = stats[:, 0, 0]
    ratio = moved.square().sum((-1, -2)).sqrt() / norm.clamp_min(1e-25)
    check(y[21][:, a].equal(base[:, a]) and not set(a) & set(b), "disjoint move")
    return y.flatten(0, 1), torch.cat(
        (stats, torch.stack((norm, ratio, torch.zeros_like(norm)), 1)[:, None]), 1
    )


def step(layer, b, h, e, stored, checks):
    mod = layer.linear_attn
    proj = mod.out_proj
    saved = []
    calls = []

    def capture(module, args):
        check(len(args) == 1 and len(saved) < 2, "projection")
        if not saved:
            saved.append(args[0])
            return None
        data = saved[0].clone()
        z = engine.pack(data)[:, :, e + 11 :, block.SL]
        ref = engine.pack(args[0])[8, :, e + 11 :, block.SL]
        base = z[5].double()
        d = ref.double() - base
        for j, q in enumerate(edits(d, stored["axis"], stored["rank"]), 8):
            z[j] = (base + q).to(z.dtype)
        check(z[8].equal(ref), "live H")
        z[24:30] = ref[None]
        saved.append(data)
        return (data,)

    def apply(module, args, kw, raw):
        check(
            not calls
            and len(saved) == 1
            and proj.bias is None
            and kw.get("cache") is None,
            "attention",
        )
        calls.append(1)
        z = engine.pack(args[0]).clone()
        z[8, :, e - 8 : e] = z[1, :, e - 8 : e]
        alt = module.forward(z.flatten(0, 1), *args[1:], **kw)
        check(
            len(saved) == 2
            and raw[:16].equal(alt[:16])
            and raw[:, : e + 11].equal(alt[:, : e + 11]),
            "unintended change",
        )
        result, angles = compare(saved[1], alt, stored, e)
        checks.append(angles.cpu().tolist())
        return result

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
        v[8:30] = v[1, None]
        v[31] = v[1]
    if i == 19:
        v[8:30, :, :e] = v[0, None, :, :e]
    if i == 27:
        v[31, :, :e] = v[0, :, :e]
    if i < 24:
        check(
            v[8:30].equal(v[5].expand_as(v[8:30]))
            and v[30].equal(v[0])
            and v[31].equal(v[7]),
            "premature",
        )
    for a, k in p.REPLAYS:
        check(v[I[a]].equal(v[I[k]]), "restoration")
    return h


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    start = time.monotonic()
    path = dest / f"sites-{job}.json"
    check(not path.exists() and len(I) == 32, "edition")
    lm, head, tok = engine.base.run.load(packed)
    stored = artifacts(lm.layers[24].linear_attn.out_proj.weight.detach(), folder, job)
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
            if i == 24:
                h = step(layer, b, state[j], e, stored, checks)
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
        "angles": checks,
        "recovery": 16,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(**vars(engine.base.cli().parse_args()))
