"""Capture replayable final-token contexts locally on the inference host only."""

import hashlib
import json
import time
from contextlib import ExitStack

import torch
from safetensors.torch import save_file

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_atlas_gpu as a
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_plane_gpu as plane
from experiments.cale import pivot_quill as p
from experiments.cale import pivot_rank_gpu as rank
from experiments.cale.causal_stats import check


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_source(layer, source, index):
    linear = layer.mlp.shared_expert.down_proj
    w = linear.weight
    original = pack_model.tensor(source, index, p.TENSOR)
    check(
        w.shape == (2048, 512)
        and w.dtype == original.dtype == torch.bfloat16
        and linear.bias is None
        and w.cpu().equal(original),
        "original down projection",
    )
    return rank.digest(w)


def collect(layer, b, h):
    with ExitStack() as stack:
        cache = a.capture(layer, stack)

        def before(_, args):
            x = args[0].reshape(64, 64, 512)
            cache["input"] = x[:, -1].clone()

        stack.enter_context(
            layer.mlp.shared_expert.down_proj.register_forward_pre_hook(before)
        )
        y = st.forward(layer, b, h)
    cache = {k: v.reshape(64, -1).contiguous() for k, v in cache.items()}
    cache["final"] = y[:, -1].clone()
    check(plane.states(cache, cache["shared"]).equal(cache["final"]), "shared state")
    return y, cache


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"quill-{job}.json"
    private = folder / f"quill-{job}.safetensors"
    spec = p.spec()
    check(
        dest.name == "pivot-380" and not path.exists() and not private.exists(),
        "destination",
    )
    check(preflight.read(p.ROOT / "pivot-quill-inputs.json") == spec, "freeze")
    lm, head, tok = base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(len(lm.layers) == 40 and file_hash(idx) == spec["index"], "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    weight = check_source(lm.layers[39], source, index)
    layout = p.layout(job)
    seq = p.encode(tok, layout)
    batches = []
    for row in seq:
        pair = []
        for tokens in [row, row[-17:] + row[:-17]]:
            b = base.batch(lm, tokens)
            pair.append((b, b.pop("initial").cpu()))
        batches.append(pair)
    caches = []
    scores = []
    tick = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = a.Grid(st.raw_experts(source, index, i))
        for pair in batches:
            (b, h), (rb, rh) = pair
            if i == 39:
                y, cache = collect(layer, b, h)
                caches.append({k: x.cpu() for k, x in cache.items()})
            else:
                y = st.forward(layer, b, h)
            u = st.forward(layer, rb, rh)
            check(y.roll(17, 0).equal(u), "permutation state")
            if i == 39:
                original = base.output(lm, head, y, b)
                rolled = base.output(lm, head, u, rb)
                check(
                    all(v[-17:] + v[:-17] == rolled[k] for k, v in original.items()),
                    "permutation scores",
                )
                scores.append(original)
            pair[:] = [(b, y.cpu()), (rb, u.cpu())]
            del y, u
        st.release(layer)
        st.progress(i, tick)
    cache = {k: torch.stack([d[k] for d in caches]) for k in caches[0]}
    check(len(scores) == 30, "batches")
    save_file(cache, private)
    data = {
        "spec": spec,
        "job": job,
        "tokens": lab_plan.digest(seq),
        "weight": weight,
        "permutation_layers": 40,
        "cache": file_hash(private),
        "native": scores,
    }
    full.atomic(path, json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, len(scores), round(time.monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
