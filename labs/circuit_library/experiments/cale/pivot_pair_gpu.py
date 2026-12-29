"""Keep every prompt's native baseline, donor and counterfactuals in one MoE invocation."""

import json
import time

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_block_gpu as block
from experiments.cale import pivot_pair as p
from experiments.cale.causal_stats import check

engine = block.engine
I = p.I


def combine(z, ref):
    """Modify only the 7 by 128 head slice, before projection."""
    base = z[I["post19"]]
    clean = z[I["clean"]]
    check(
        z[8:20].equal(base.expand_as(z[8:20]))
        and z[20:].equal(clean.expand_as(z[20:])),
        "backgrounds",
    )
    for name, pos in p.CHOICES.items():
        if pos:
            z[I[name]][:, list(pos)] = ref[:, list(pos)]
    rebuild = z[I["rebuild"]]
    rebuild.copy_(ref)
    rebuild[:, list(p.OTHER)] = base[:, list(p.OTHER)]
    donor = clean.flip(0)
    avg = ((donor.float() + clean.float()) / 2).to(z.dtype)
    for ext, sites in p.NEIGHBORS.items():
        idx = list(sites)
        z[I["swap" + ext]][:, idx] = donor[:, idx]
        z[I["neutral" + ext]][:, idx] = avg[:, idx]
        z[I["zero" + ext]][:, idx] = 0
    for tag, idx in [("first", p.A), ("second", p.B)]:
        z[I["swap." + tag]][:, idx] = donor[:, idx]
    repair = z[I["repair"]]
    repair.copy_(z[I["zero"]])
    repair[:, list(p.prior.LINES)] = clean[:, list(p.prior.LINES)]
    check(repair.equal(clean) and rebuild.equal(z[I["pair"]]), "restore values")


def control(y, e):
    a = [e + 11 + k for k in p.prior.LINES]
    b = [k - 1 for k in a]
    base = y[I["none"]]
    check(y[17:20].equal(base.expand_as(y[17:20])), "control inputs")
    original = base[:, a]
    edited = y[I["pair"]][:, a]
    values, stats = block.rotated(original, edited)
    y[I["plus"]][:, a] = values[1]
    y[I["minus"]][:, a] = values[2]
    y[I["move"]][:, b] = (base[:, b].float() + edited.float() - original.float()).to(
        y.dtype
    )
    moved = y[I["move"]][:, b].float() - base[:, b].float()
    norm = stats[:, 0, 0]
    ratio = moved.square().sum((-1, -2)).sqrt() / norm.clamp_min(1e-25)
    return (
        torch.cat(
            (stats, torch.stack((norm, ratio, torch.zeros_like(norm)), 1)[:, None]), 1
        )
        .cpu()
        .tolist()
    )


def step(layer, b, h, e, checks):
    mod = layer.linear_attn
    proj = mod.out_proj
    saved = []

    def capture(module, args):
        check(len(args) == 1 and len(saved) < 2, "projection")
        if not saved:
            saved.append(args[0])
            return None
        v = engine.pack(saved[0]).clone()
        ref = engine.pack(args[0])[I["live"], :, e + 11 :, block.SL]
        combine(v[:, :, e + 11 :, block.SL], ref)
        saved.append(None)
        return (v.flatten(0, 1),)

    def edit(module, args, kw, raw):
        check(
            len(saved) == 1 and proj.bias is None and kw.get("cache") is None,
            "attention",
        )
        z = engine.pack(args[0]).clone()
        z[I["live"], :, e - 8 : e] = z[1, :, e - 8 : e]
        alt = module.forward(z.flatten(0, 1), *args[1:], **kw)
        check(
            len(saved) == 2
            and raw[:16].equal(alt[:16])
            and raw[:, : e + 11].equal(alt[:, : e + 11]),
            "source",
        )
        y = engine.pack(alt).clone()
        checks.append(control(y, e))
        return y.flatten(0, 1)

    pre = proj.register_forward_pre_hook(capture)
    hook = mod.register_forward_hook(edit, with_kwargs=True)
    try:
        out = st.forward(layer, b, h)
        check(len(saved) == 2, "hook")
        return out
    finally:
        pre.remove()
        hook.remove()


def boundary(h, e, i):
    z = engine.pack(h)
    if i <= 15:
        check(z.equal(z[0].expand_as(z)), "paired")
    h[:16] = engine.anchor.mix(h[:16], i, e)
    if i == 15:
        z[8:20] = z[1, None]
    if i == 19:
        z[8:20, :, :e] = z[0, None, :, :e]
    if i < 24:
        check(
            z[8:20].equal(z[5].expand_as(z[8:20]))
            and z[20:].equal(z[0].expand_as(z[20:])),
            "early",
        )


def schedule(seq):
    return seq * 32


@torch.inference_mode()
def drive(dest, packed, source, job, spec, key, rows, edit, cut, reader=None):
    start = time.monotonic()
    path = dest / f"{key}-{job}.json"
    check(not path.exists() and len(spec.I) == 32, "edition")
    lm, head, tok = engine.base.run.load(packed)
    checks = []
    seqs, meta = spec.prepare(tok)
    check(meta == spec.inputs(), "token identity")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    batches = []
    state = []
    for seq, m, words in zip(
        seqs,
        meta["meta"],
        [w for w in spec.panels() for _ in spec.timing.PROMPTS],
        strict=True,
    ):
        for w in words[job::3]:
            seqs_w = rows(seq[w])
            e = m["start"][0]
            check(len(seqs_w) == 64 and len(set(map(len, seqs_w))) == 1, "unpadded")
            b = engine.base.run.batch(lm, seqs_w)
            state.append(b.pop("initial").cpu())
            batches.append((b, e))
    check(
        len(state) == 128
        and len(lm.layers) == 40
        and sum(z.nbytes for z in state) < 10 * 2**30,
        "budget",
    )
    scores = []
    hooks = 1
    recovery = getattr(spec, "RECOVERY", 16)
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        receiving = reader is not None and i in spec.steps
        hooks += int(receiving)
        for j, (b, e) in enumerate(batches):
            if i == 24:
                h = edit(layer, b, state[j], e, checks)
            elif receiving:
                h = reader(layer, b, state[j], e, i, spec.steps[i], checks[j])
            else:
                h = st.forward(layer, b, state[j])
            cut(h, e, i)
            v = engine.pack(h)
            if reader is None or i >= 40 - recovery:
                for a, t in spec.REPLAYS:
                    span = (
                        slice(-1, None)
                        if a in getattr(spec, "FINAL_ONLY", ())
                        else slice(None)
                    )
                    check(
                        v[spec.I[a], :, span].equal(v[spec.I[t], :, span]),
                        "restoration",
                    )
            state[j] = h.cpu()
            if i == 39:
                rec = engine.base.run.output(lm, head, h, b)
                for a, t in spec.REPLAYS:
                    u, r = 2 * spec.I[a], 2 * spec.I[t]
                    check(
                        all(f[u : u + 2] == f[r : r + 2] for f in rec.values()),
                        "logit replay",
                    )
                scores.append(rec)
            del h, v
        st.release(layer)
        st.progress(i, start)
    check(len(scores) == len(checks) == 128, "counts")
    result = {
        **spec.metadata(job),
        "scores": scores,
        "hooks": hooks,
        "audit": checks,
        "recovery": recovery,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


def run(dest, packed, source, folder, job):
    drive(dest, packed, source, job, p, "pair", schedule, step, boundary)


if __name__ == "__main__":
    run(**vars(engine.base.cli().parse_args()))
