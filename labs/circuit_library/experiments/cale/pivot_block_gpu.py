"""Edit copied projections and independently intervene on a single head's message."""

import json
import time

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_block as p
from experiments.cale import pivot_timing_gpu as g
from experiments.cale.causal_stats import check

engine = g.engine
I = p.I
SL = slice(p.START, p.END)


def variants(weight, record):
    expected = p.projection()
    sha = p.bank.fingerprint
    check(
        sha(weight) == expected["sha256"]
        and sha(record) == expected["heads"][p.TARGET]["block_sha256"],
        "independent weights",
    )
    altered = {}
    for tag, h in zip(("zero", "near", "random"), (p.TARGET, *p.CONTROLS), strict=True):
        blank = weight.clone()
        blank[:, 128 * h : 128 * (h + 1)] = 0
        check(sha(blank) == expected["heads"][h]["ablated_sha256"], "deletion hash")
        altered[tag] = blank
    for name, z in zip(
        ("restore", "plus", "minus"), (record, *p.bank.controls(record)), strict=True
    ):
        w = altered["zero"].clone()
        w[:, SL] = z
        altered[name] = w
    check(sha(altered["restore"]) == sha(weight), "recovery")
    for key, field in (("plus", "positive_sha256"), ("minus", "negative_sha256")):
        check(
            sha(altered[key][:, SL]) == expected["heads"][p.TARGET][field],
            "rotation hash",
        )
    return altered


def rotated(base, alternative):
    dx = alternative.float() - base.float()
    d = dx.unflatten(-1, (-1, 2))
    orthogonal = torch.stack((-d[..., 1], d[..., 0]), -1).flatten(-2)
    magnitude = dx.square().sum((-1, -2)).sqrt()
    out = [alternative]
    measures = []
    for z in (orthogonal, -orthogonal):
        change = (base.float() + z).to(base.dtype)
        actual = change.float() - base.float()
        length = actual.square().sum((-1, -2)).sqrt()
        ratio = length / magnitude.clamp_min(1e-25)
        cos = (actual * dx).sum((-1, -2)) / (length * magnitude).clamp_min(1e-25)
        out.append(change)
        measures.append(torch.stack((magnitude, ratio, cos), -1))
    return out, torch.stack(measures, dim=-2)


def intervene(layer, b, h, e, weights, checks):
    mod = layer.linear_attn
    proj = mod.out_proj
    check(proj.bias is None, "unexpected bias")
    saved = []
    calls = []

    def capture(module, args):
        check(len(args) == 1 and len(saved) < 2, "projection count")
        if not saved:
            saved.append(args[0])
            return None
        v = saved[0].clone()
        v[52:, e + 11 :, SL] = args[0][52:, e + 11 :, SL]
        saved.append(None)
        return (v,)

    def edit(module, args, kw, raw):
        check(
            not calls and len(saved) == 1 and kw.get("cache") is None, "attention count"
        )
        calls.append(1)
        z = engine.pack(args[0]).clone()
        z[26:29, :, e - 8 : e] = z[1, None, :, e - 8 : e]
        z[29:, :, e - 8 : e] = z[0, None, :, e - 8 : e]
        changed = module.forward(z.flatten(0, 1), *args[1:], **kw)
        check(
            len(saved) == 2
            and changed[:52].equal(raw[:52])
            and changed[:, : e + 11].equal(raw[:, : e + 11]),
            "unexpected read",
        )
        y = engine.pack(raw).clone()
        for tag, w in weights.items():
            out = engine.pack(torch.nn.functional.linear(saved[0], w))
            if tag == "restore":
                check(out.flatten(0, 1).equal(raw), "independent projection")
            for key in p.BACKGROUND:
                j = I[f"{key}.{tag}"]
                y[j] = out[j]
            del out
        alt = engine.pack(changed)
        parts = []
        for start, ref in ((26, 5), (29, 7)):
            check(
                y[start : start + 3].equal(y[ref].expand_as(y[start : start + 3])),
                "original message",
            )
            check(
                alt[start : start + 3].equal(
                    alt[start].expand_as(alt[start : start + 3])
                ),
                "altered message",
            )
            values, stats = rotated(y[ref, :, e + 11 :], alt[start, :, e + 11 :])
            y[start : start + 3, :, e + 11 :] = torch.stack(values)
            parts.append(stats)
        checks.append(torch.stack(parts).cpu().tolist())
        return y.flatten(0, 1)

    a = proj.register_forward_pre_hook(capture)
    t = mod.register_forward_hook(edit, with_kwargs=True)
    try:
        y = st.forward(layer, b, h)
        check(calls == [1] and len(saved) == 2, "hooks")
        return y
    finally:
        t.remove()
        a.remove()


def boundary(h, e, i):
    v = engine.pack(h)
    if i <= 15:
        check(v.equal(v[0].expand_as(v)), "unmatched")
    h[:16] = engine.anchor.mix(h[:16], i, e)
    if i == 15:
        v[14:] = v[1, None]
    if i == 19:
        v[14:20, :, :e] = v[0, None, :, :e]
        v[26:29, :, :e] = v[0, None, :, :e]
    if i == 27:
        v[20:26, :, :e] = v[0, None, :, :e]
        v[29:, :, :e] = v[0, None, :, :e]
    if i < 24:
        for start, end, k in (
            (8, 14, 0),
            (14, 20, 5),
            (20, 26, 7),
            (26, 29, 5),
            (29, 32, 7),
        ):
            check(
                v[start:end].equal(v[k].expand_as(v[start:end])), "unmatched reference"
            )
    for tag, original in p.REPLAYS:
        check(v[I[tag]].equal(v[I[original]]), "recovered states")
    return h


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    start = time.monotonic()
    path = dest / f"block-{job}.json"
    check(not path.exists() and len(I) == 32, "edition")
    lm, head, tok = engine.base.run.load(packed)
    weights = variants(
        lm.layers[24].linear_attn.out_proj.weight.detach(),
        load_file(folder / "private-columns.safetensors")["3"].to("cuda"),
    )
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
            h = (
                intervene(layer, b, state[j], e, weights, checks)
                if i == 24
                else st.forward(layer, b, state[j])
            )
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
