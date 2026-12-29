"""One forward pass per list. All interventions share routing kernels and positions."""

import json
import time

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_native_gpu as base
from experiments.cale import pivot_path_gpu as edit
from experiments.cale import pivot_relay as p
from experiments.cale.causal_stats import check

I = p.INDEX


def pack(h):
    check(len(h) == len(I) * 2, "arm batch")
    return h.unflatten(0, (len(I), 2))


def transfers(layer_id):
    return {
        tag: p.REGIONS.get(tag, p.REGIONS["all"])
        for tag in p.TRACKS
        if layer_id in p.STAGES.get(tag, p.LAYERS)
    }


def copy_outputs(z, e, i):
    check(z.ndim >= 3 and z.shape[1] == e + 18, "attention positions")
    before = pack(z)
    out = before.clone()
    # At every receiver position use the same direction of the opposite condition.
    for tag, relative in transfers(i).items():
        pos = [e + k for k in relative]
        out[I["send." + tag], :, pos] = before[I["prefix"], :, pos]
        out[I["hold." + tag], :, pos] = before[I["clean"], :, pos]
    t = I["rescue"]
    check(before[t].equal(before[I["prefix"]]), "restoration input")
    out[t, :, e:] = before[I["clean"], :, e:]
    out[t, :, e:] = before[I["prefix"], :, e:]
    check(out[t].equal(before[t]), "hook restore")
    return out.flatten(0, 1)


def step(layer, b, h, e, i):
    if i not in p.LAYERS:
        return st.forward(layer, b, h)
    linear = layer.layer_type == "linear_attention"
    check(linear == (i in p.STAGES["linear"]), "wrong attention")
    target = layer.linear_attn if linear else layer.self_attn
    calls = []

    def hook(module, args, out):
        calls.append(i)
        if isinstance(out, tuple):
            return (copy_outputs(out[0], e, i), *out[1:])
        return copy_outputs(out, e, i)

    handle = target.register_forward_hook(hook)
    try:
        y = st.forward(layer, b, h)
        check(calls == [i], "hook count")
        return y
    finally:
        handle.remove()


def boundary(h, e, i):
    v = pack(h)
    if i <= 15:
        check(v.equal(v[0].expand_as(v)), "before exchange")
    if i == 15:
        originals = h[:4].clone()
        for tag in ("prefix", "rot+", "rot-", "undo"):
            v[I[tag]] = edit.source(originals, e, tag)[2:4]
        for tag in p.TAGS[5:]:
            if not tag.startswith("send."):
                v[I[tag]] = v[I["prefix"]]
    clean = v[I["clean"]]
    switched = v[I["prefix"]]
    for cutoff in p.old.CUTS:
        a = v[I[f"post{cutoff}"]]
        if i <= cutoff:
            check(a.equal(switched), "common history")
            if i == cutoff:
                a[:, :e] = clean[:, :e]
    if i == 19:
        check(v[I["late"]].equal(switched), "late history")
        v[I["late"], :, e:] = clean[:, e:]
        check(
            all(
                v[I[d + "." + name]].equal(ref)
                for d, ref in (("send", clean), ("hold", switched))
                for name in p.TRACKS
            ),
            "baseline",
        )
    if i == 27:
        v[I["late"] :, :, :e] = clean[None, :, :e]
    check(v[I["undo"]].equal(clean), "undo")
    check(v[I["rescue"]].equal(v[I["post27"]]), "rescue")
    return h


def ensure_output(rec):
    for a, b in (("clean", "undo"), ("rescue", "post27")):
        check(
            all(
                x[2 * I[a] : 2 * I[a] + 2] == x[2 * I[b] : 2 * I[b] + 2]
                for x in rec.values()
            ),
            "replay",
        )


def setup(packed, source, job):
    lm, head, tok = base.run.load(packed)
    seqs, meta = p.prepare(tok)
    check(meta == p.inputs(), "input mismatch")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    batches = [
        (base.run.batch(lm, seq[w] * len(I)), m["start"][0])
        for seq, m, items in zip(seqs, meta["meta"], p.panels(), strict=True)
        for w in items[job::3]
    ]
    check(
        len(batches) == 64 and all(b["x"].shape == (64, e + 18) for b, e in batches),
        "packing",
    )
    check(
        sum(b["initial"].nbytes for b, e in batches) < 10 * 2**30
        and len(lm.layers) == 40,
        "budget",
    )
    return lm, head, index, batches


@torch.inference_mode()
def main(dest, packed, source, folder, job):
    t = time.monotonic()
    path = dest / f"relay-{job}.json"
    check(not path.exists(), "duplicate")
    lm, head, index, batches = setup(packed, source, job)
    state = [b.pop("initial") for b, e in batches]
    scores = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for j, (b, e) in enumerate(batches):
            h = boundary(step(layer, b, state[j], e, i), e, i)
            state[j] = h.cpu()
            if i == 39:
                rec = base.run.output(lm, head, h, b)
                ensure_output(rec)
                scores.append(rec)
            del h
        st.release(layer)
        st.progress(i, t)
    result = {**p.metadata(job), "scores": scores, "replay": 40, "hooks": len(p.LAYERS)}
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    main(**vars(base.cli().parse_args()))
