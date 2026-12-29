"""A frozen single-row writer with bounded rotated controls and causal route tests."""

import hashlib
import json
import time

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_dial_gpu as d
from experiments.cale import pivot_writer as p
from experiments.cale.causal_stats import check

I = p.I


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save(path, center, direction):
    check(not path.exists(), "private artifact exists")
    offset = (center * direction).sum() / direction.square().sum()
    save_file(
        {"direction": direction.contiguous().cpu(), "offset": offset.reshape(1).cpu()},
        path,
    )
    return digest(path)


def read(path, expected, device):
    check(digest(path) == expected, "changed writer")
    bundle = load_file(path)
    check(
        set(bundle) == {"direction", "offset"} and bundle["offset"].shape == (1,),
        "unexpected payload",
    )
    vector = bundle["direction"].to(device)
    check(
        vector.ndim == 2
        and vector.shape[0] == 8
        and vector.shape[1] % 2 == 0
        and vector.dtype == torch.double
        and vector.square().sum().item() > 0,
        "shape",
    )
    check(all(torch.isfinite(x).all().item() for x in bundle.values()), "finite axis")
    return vector, bundle["offset"].to(device)


def render(values, axis, q, turn=0):
    # Accept a single state as [8,D]. Leading dimensions are independent samples.
    v, offset = axis
    check(
        values.shape[-2:] == v.shape and turn in (-1, 0, 1) and -0.5 <= q <= 0.5,
        "writer request",
    )
    x = values.double()
    s = (x * v).sum((-2, -1), keepdim=True) / v.square().sum() - offset
    delta = (q - s) * v
    if turn:
        delta = turn * d.edit.rotate(delta)
    return (x + delta).to(values.dtype)


def edits(x, axis):
    check(x.ndim == 3 and x.shape[0] == 2, "endpoint pair")
    out = {"clean": x, "mid": render(x, axis, 0.0), "swap": x.flip(0)}
    for name, sign in zip(p.GOALS, (-1, 1), strict=True):
        prefix = name + "."
        for k, q in p.LEVELS.items():
            out[prefix + k] = render(x, axis, sign * q)
        out[prefix + "plus"] = render(x, axis, sign * 0.5, 1)
        out[prefix + "minus"] = render(x, axis, sign * 0.5, -1)
        for tag in p.OPERATIONS:
            if prefix + tag not in out:
                out[prefix + tag] = (
                    x if tag.startswith("send_") else out[prefix + "set"]
                )
    written = out["last.set"].double()
    out["undo"] = (written + (x.double() - written)).to(x.dtype)
    return torch.stack([out[k] for k in p.TAGS])


def change(z, e):
    a = z.unflatten(0, (32, 2))
    out = a.clone()
    for goal in p.GOALS:
        for region, sites in p.ROUTES.items():
            pos = [e + i for i in sites]
            out[I[goal + ".send_" + region], :, pos] = a[I[goal + ".set"], :, pos]
            out[I[goal + ".hold_" + region], :, pos] = a[0, :, pos]
    return out.flatten(0, 1)


def step(layer, b, h, e, i):
    if i not in p.edge.LINEAR:
        return st.forward(layer, b, h)
    check(layer.layer_type == "linear_attention", "layer type")
    calls = []

    def transfer(module, args, out):
        calls.append(i)
        return change(out, e)

    handle = layer.linear_attn.register_forward_hook(transfer)
    try:
        y = st.forward(layer, b, h)
        check(calls == [i], "hook count")
        return y
    finally:
        handle.remove()


def boundary(h, e, i, axis):
    a = h.unflatten(0, (32, 2))
    if i <= 15:
        check(a.equal(a[0].expand_as(a)), "initial copies")
    if i == 15:
        a[:, :, e - 8 : e] = edits(a[0, :, e - 8 : e], axis)
    check(a[0].equal(a[I["undo"]]), "undo state")
    for goal in p.GOALS:
        donor = a[I[goal + ".set"]]
        for tag in (
            "post19",
            "post27",
            *(kind + "_" + t for kind in ("send", "hold") for t in p.ROUTES),
        ):
            branch = a[I[goal + "." + tag]]
            cut = 19 if tag == "post19" else 27
            if i <= (19 if "_" in tag else cut):
                check(
                    branch.equal(a[0] if tag.startswith("send_") else donor),
                    "early drift",
                )
            if i == cut:
                branch[:, :e] = a[0, :, :e]
    return h


@torch.inference_mode()
def main(dest, packed, source, folder, job):
    start = time.monotonic()
    file = dest / f"writer-{job}.json"
    private = dest / f"private-axis-{job}.safetensors"
    check(not file.exists() and not private.exists(), "run exists")
    lm, head, tok = d.base.run.load(packed)
    pair, seqs, meta = p.prepare(tok)
    check(meta == p.inputs(), "tokens")
    probe = d.base.run.batch(lm, pair * 8)
    h0 = probe.pop("initial")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    batches = [
        (d.base.run.batch(lm, seq[w] * len(I)), m["start"][0])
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
    axis = None
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        if i <= 15:
            h0 = st.forward(layer, probe, h0)
            if i == 15:
                fit, meta0 = d.basis(h0, meta["base"]["start"][0])
                check(
                    meta0["sha256"] == p.BASIS and meta0["shape"] == [2, 8, 8192],
                    "different fit",
                )
                sha = save(private, *fit)
                del fit, h0
                axis = read(private, sha, "cuda")
        for j, (b, e) in enumerate(batches):
            h = boundary(step(layer, b, state[j], e, i), e, i, axis)
            state[j] = h.cpu()
            if i == 39:
                rec = d.base.run.output(lm, head, h, b)
                check(all(v[:2] == v[2:4] for v in rec.values()), "undo logits")
                scores.append(rec)
            del h
        st.release(layer)
        st.progress(i, start)
    result = {
        **p.metadata(job),
        "scores": scores,
        "basis": p.BASIS,
        "writer": sha,
        "bytes": private.stat().st_size,
        "replay": 40,
        "hooks": len(p.edge.LINEAR),
    }
    full.atomic(file, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main(**vars(d.base.cli().parse_args()))
