"""Factorial head interventions with a nested site-specific column repair."""

import json
import time

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_block_gpu as block
from experiments.cale import pivot_branch as p
from experiments.cale import pivot_subset_gpu as group
from experiments.cale.causal_stats import check

engine = group.engine
I = p.I
CUT = [I[k] for k in p.ARMS if k.startswith("cut.")]
ADD = [j for j in range(8, 32) if j not in CUT]


def layout(i, device):
    mask = torch.zeros(32, 18, p.screen.scan.HEADS[i], dtype=torch.bool)
    donors = list(range(8))
    for tag in p.ARMS[8:]:
        ids = p.heads(tag, i)
        if ids:
            mask[I[tag], 11:, list(ids)] = True
        donors.append(int(I[tag] not in CUT))
    return torch.tensor(donors, device=device), mask.to(device)


def repair(y, data, weights, e):
    check(
        y.shape[2] == e + 18
        and y[18:28].equal(y[8].expand_as(y[18:28]))
        and y[28].equal(y[5])
        and y[29].equal(y[8]),
        "edited branch identity",
    )

    def project(tag):
        return engine.pack(torch.nn.functional.linear(data, weights[tag]))

    full = project("restore")
    check(y.equal(full), "archive projection")
    blank = project("zero")
    check(blank[8].equal(blank[28]) and blank[8].equal(blank[18]), "removal symmetry")
    tail = slice(e + 11, None)
    z = blank[18]
    fixed = full[19]
    out = y.clone()
    out[18:30] = blank[18:30]
    out[I["reload"]] = fixed
    out[I["tail"], :, tail] = fixed[:, tail]
    out[I["elsewhere"], :, : e + 11] = fixed[:, : e + 11]
    out[I["join"]] = out[I["elsewhere"]]
    out[I["join"], :, tail] = out[I["tail"], :, tail]
    out[I["native"], :, tail] = full[I["post19"], :, tail]
    out[I["blank2"]] = project("near")[I["blank2"]]
    out[I["blank11"]] = project("random")[I["blank11"]]
    values, stats = block.rotated(z[:, tail], fixed[:, tail])
    out[I["plus"], :, tail] = values[1]
    out[I["minus"], :, tail] = values[2]
    dst = [e + t for t in p.timing.SITES["seps"]]
    delta = fixed[:, tail].float() - z[:, tail].float()
    out[I["move"]][:, dst] = (z[:, dst].float() + delta).to(z.dtype)
    moved = out[I["move"]][:, dst].float() - z[:, dst].float()
    norm = stats[:, 0, 0]
    ratio = moved.square().sum((-1, -2)).sqrt() / norm.clamp_min(1e-25)
    # Relocation is disjoint from the tail even after rounding.
    check(out[I["move"], :, tail].equal(z[:, tail]), "disjoint")
    geometry = torch.stack((norm, ratio, torch.zeros_like(norm)), dim=-1)
    return out, torch.cat((stats, geometry[:, None]), 1)


def step(layer, b, h, e, i, config, weights, checks):
    if i not in config:
        return st.forward(layer, b, h)
    target, proj = group.discovery.attention(layer, i)
    donors, take = config[i]
    saved = []
    calls = []

    def capture(module, args):
        check(len(args) == 1 and len(saved) < 2, "projector call")
        if not saved:
            saved.append(args[0])
            return None
        mix = group.columns(saved[0], args[0], e, take)
        saved.append(mix)
        return (mix,)

    def replace(module, args, kwargs, raw):
        check(
            not calls
            and len(saved) == 1
            and kwargs.get("cache") is None
            and kwargs.get("past_key_values") is None,
            "attention cache",
        )
        calls.append(i)
        rerun = module.forward(
            group.discovery.g.hybrid(args[0], e, donors), *args[1:], **kwargs
        )
        a, b = (raw[0], rerun[0]) if isinstance(raw, tuple) else (raw, rerun)
        check(
            a[:16].equal(b[:16]) and a[:, : e + 11].equal(b[:, : e + 11]),
            "pre-list edits",
        )
        if i != 24:
            return rerun
        check(proj.bias is None and not isinstance(raw, tuple), "linear")
        repaired, metrics = repair(engine.pack(b), saved[1], weights, e)
        checks.append(metrics.cpu().tolist())
        return repaired.flatten(0, 1)

    a = proj.register_forward_pre_hook(capture)
    t = target.register_forward_hook(replace, with_kwargs=True)
    try:
        result = st.forward(layer, b, h)
        check(calls == [i] and len(saved) == 2, "hook count")
        return result
    finally:
        t.remove()
        a.remove()


def boundary(h, e, i):
    v = engine.pack(h)
    if i <= 15:
        check(v.equal(v[0].expand_as(v)), "unmatched")
    h[:16] = engine.anchor.mix(h[:16], i, e)
    if i == 15:
        v[8:] = v[1, None]
    if i == 19:
        v[ADD, :, :e] = v[0, None, :, :e]
    if i == 27:
        v[CUT, :, :e] = v[0, None, :, :e]
    if 15 <= i < 24:
        check(
            v[8].equal(v[5])
            and v[9].equal(v[7])
            and v[18:30].equal(v[5].expand_as(v[18:30])),
            "premature split",
        )
    for tag, ref in p.REPLAYS:
        check(v[I[tag]].equal(v[I[ref]]), "repaired state")
    return h


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    start = time.monotonic()
    path = dest / f"branch-{job}.json"
    check(not path.exists() and len(I) == 32, "edition")
    lm, head, tok = engine.base.run.load(packed)
    weights = block.variants(
        lm.layers[24].linear_attn.out_proj.weight.detach(),
        load_file(folder / "private-columns.safetensors")["3"].to("cuda"),
    )
    config = {i: layout(i, "cuda") for i in p.screen.scan.LAYERS}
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
            h = boundary(step(layer, b, state[j], e, i, config, weights, checks), e, i)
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
        "hooks": 8,
        "angles": checks,
        "recovery": 16,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(**vars(engine.base.cli().parse_args()))
