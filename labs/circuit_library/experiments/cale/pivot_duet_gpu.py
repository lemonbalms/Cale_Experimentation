"""Capture the exact gate times up product at the final token for paired interventions."""

import json
import time
from contextlib import ExitStack

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_atlas_gpu as a
from experiments.cale import pivot_duet as d
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_plane_gpu as plane
from experiments.cale import pivot_quill_edit_gpu as e
from experiments.cale import pivot_quill_gpu as capture
from experiments.cale.causal_stats import check


def collect(layer, b, h):
    pieces = {}
    mlp = layer.mlp.shared_expert

    def save(name):
        def hook(_, args, out):
            v = mlp.act_fn(out) if name == "gate" else out
            pieces[name] = v.reshape(64, 64, 512)[:, -1].clone()

        return hook

    with ExitStack() as stack:
        stack.enter_context(mlp.gate_proj.register_forward_hook(save("gate")))
        stack.enter_context(mlp.up_proj.register_forward_hook(save("up")))
        y, data = capture.collect(layer, b, h)
    check((pieces["gate"] * pieces["up"]).equal(data["input"]), "gate product")
    return y, data, pieces


def mix(parts, index, which):
    gate, up = parts["gate"], parts["up"]
    out = gate * up
    peer = torch.arange(len(gate), device=gate.device) ^ 1
    if which == "both":
        out[:, index] = gate[peer, index] * up[peer, index]
        check(out[:, index].equal((gate * up)[peer, index]), "exchange")
    elif which == "up":
        out[:, index] = gate[:, index] * up[peer, index]
    elif which == "gate":
        out[:, index] = gate[peer, index] * up[:, index]
    else:
        raise ValueError("operation")
    return out


def evaluate(lm, head, w, cache, parts, native):
    original = w.clone()
    input_data = cache["input"]
    answer = {"last": torch.zeros(64, dtype=torch.long, device=w.device)}
    state = {}
    movements = {}
    edited = w.clone()
    for arm in d.ARMS:
        edited.copy_(original)
        x = input_data
        index = d.COLUMNS[1 if arm == "matched" or arm.endswith("_ctl") else 0]
        if arm in ("cut", "matched", "restore"):
            edited[:, index] = 0
            if arm == "restore":
                edited[:, index] = original[:, index]
                check(edited.equal(original), "restore weights")
        elif arm != "clean":
            x = mix(parts, index, arm.removesuffix("_ctl"))
        z = e.project(x, edited)
        y = plane.states(cache, z)
        scores = base.output(lm, head, y[:, None], answer)
        if arm in ("clean", "restore"):
            check(
                z.equal(cache["shared"])
                and y.equal(cache["final"])
                and scores == native,
                "exact replay",
            )
        movements[arm] = (z.float() - cache["shared"].float()).norm(dim=1).tolist()
        state[arm] = scores
    check(w.equal(original), "source")
    return {"scores": state, "distance": movements}


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"duet-{job}.json"
    check(
        dest.name == "pivot-383"
        and not path.exists()
        and d.spec() == preflight.read(d.ROOT / "pivot-duet-inputs.json"),
        "destination",
    )
    lm, head, tok = base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(
        capture.file_hash(idx) == d.spec()["index"] and len(lm.layers) == 40,
        "checkpoint",
    )
    index = preflight.check_index(preflight.read(idx))
    weight = capture.check_source(lm.layers[39], source, index)
    module = lm.layers[39].mlp.shared_expert
    refs = {}
    for k in ("gate_proj", "up_proj"):
        actual = getattr(module, k).weight
        raw = pack_model.tensor(source, index, d.p.TENSOR.replace("down_proj", k))
        check(
            actual.cpu().equal(raw) and raw.dtype == actual.dtype == torch.bfloat16,
            "source tensor",
        )
        refs[k] = e.digest(raw)
    w = module.down_proj.weight
    seq = d.p.encode(tok, d.layout(job))
    batches = []
    for row in seq:
        pair = []
        for tokens in [row, row[-17:] + row[:-17]]:
            b = base.batch(lm, tokens)
            pair.append((b, b.pop("initial").cpu()))
        batches.append(pair)
    tick = time.monotonic()
    rows = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = a.Grid(st.raw_experts(source, index, i))
        for pair in batches:
            (b, h), (rb, rh) = pair
            if i == 39:
                y, cache, parts = collect(layer, b, h)
            else:
                y = st.forward(layer, b, h)
            u = st.forward(layer, rb, rh)
            check(y.roll(17, 0).equal(u), "state ordering")
            if i == 39:
                native = base.output(lm, head, y, b)
                rotated = base.output(lm, head, u, rb)
                check(
                    all(v[-17:] + v[:-17] == rotated[k] for k, v in native.items()),
                    "native scores",
                )
                rows.append(evaluate(lm, head, w, cache, parts, native))
            pair[:] = [(b, y.cpu()), (rb, u.cpu())]
            del y, u
        st.release(layer)
        st.progress(i, tick)
    out = {
        "job": job,
        "spec": d.spec(),
        "layout": lab_plan.digest(d.layout(job)),
        "tokens": lab_plan.digest(seq),
        "permutation_layers": 40,
        "weight": weight,
        "parts": refs,
        "norms": w[:, list(d.COLUMNS)].cpu().double().norm(dim=0).tolist(),
        "rows": rows,
    }
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
