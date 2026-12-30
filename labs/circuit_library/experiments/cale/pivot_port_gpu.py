"""Test the selected write in natural forward passes and separate value from gain."""

import json
import time
from contextlib import ExitStack

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_atlas_gpu as grid
from experiments.cale import pivot_duet_gpu as duet
from experiments.cale import pivot_ferry_gpu as ferry
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_port as p
from experiments.cale import pivot_quill_gpu as capture
from experiments.cale.causal_stats import check


def variants(start, value, gain, make_control=ferry.reflect):
    peer = torch.arange(64, device=start.device) ^ 1

    def inject(v, g):
        return (v[:, None, :] * g[:, :, None]).flatten(1)

    w = inject(value, gain)
    native = start + w
    changed = start + w[peer]
    control, stats = make_control(native, changed)
    check(inject(value[peer], gain[peer]).equal(w[peer]), "joint swap")
    states = {
        "clean": native,
        "pair": changed,
        "other": control,
        "value": start + inject(value[peer], gain),
        "gain": start + inject(value, gain[peer]),
        "undo": start + w[peer][peer],
    }
    check(states["undo"].equal(native), "cancel")
    return states, stats


def patch(layer, b, h, arm, cache, control):
    def gains(_, args, y):
        cache["start"] = y[1][:, -1].clone()
        cache["gain"] = y[2][:, -1].clone()

    def attention(_, args, y):
        x = y[0] if isinstance(y, tuple) else y
        states, stats = variants(cache["start"], x[:, -1], cache["gain"], control)
        cache["states"] = states
        cache["stats"] = stats

    def inject(_, args):
        x = args[0]
        check(x[:, -1].equal(cache["states"]["clean"]), "pre-MLP replay")
        if arm != "clean":
            result = x.clone()
            result[:, -1] = cache["states"][arm]
            return (result,)

    with ExitStack() as stack:
        if arm == "clean":
            mod = (
                layer.linear_attn
                if layer.layer_type == "linear_attention"
                else layer.self_attn
            )
            stack.enter_context(
                layer.attn_hyper_connection.register_forward_hook(gains)
            )
            stack.enter_context(mod.register_forward_hook(attention))
        stack.enter_context(
            layer.mlp_hyper_connection.register_forward_pre_hook(inject)
        )
        return st.forward(layer, b, h)


def step(layer, lm, head, i, trial, control=ferry.reflect):
    b, rb = trial["b"]
    states = trial["states"]
    cache = {}
    contexts = {}

    def run(k):
        if i == 38:
            return patch(layer, b, states["clean"], k, cache, control)
        if i == 39:
            y, c, v = duet.collect(layer, b, states[k])
            contexts[k] = (c, v)
            return y
        return st.forward(layer, b, states["clean"])

    clean = run("clean")
    u = st.forward(layer, rb, trial["roll"])
    check(clean.roll(17, 0).equal(u), "native order")
    trial["roll"] = u.cpu()
    if i == 39:
        native = base.output(lm, head, clean, b)
        rolled = base.output(lm, head, u, rb)
        check(
            all(v[-17:] + v[:-17] == rolled[k] for k, v in native.items()),
            "score rotation",
        )
    del u
    nxt = {"clean": clean.cpu()}
    if i >= 38:
        for k in p.ARMS:
            y = run(k)
            check(y[:, :-1].equal(clean[:, :-1]), "prefix states")
            if k == "undo":
                check(y.equal(clean), "restoration")
            if i < 39:
                nxt[k] = y.cpu()
            del y
    if i == 38:
        trial["reflection"] = cache["stats"].tolist()
        base_state = cache["states"]["clean"].double()
        trial["dose"] = torch.stack(
            [
                (cache["states"][a].double() - base_state).norm(dim=1)
                for a in p.f.MATCHED
            ],
            dim=1,
        ).tolist()
    if i == 39:
        result = ferry.local(
            lm, head, layer.mlp.shared_expert.down_proj.weight, contexts, p.SCORES
        )
        check(result["scores"]["clean"] == native, "native replay")
        trial["out"] = dict(result, dose=trial["dose"], reflection=trial["reflection"])
    trial["states"] = nxt


@torch.inference_mode()
def compute(packed, source, job, callback, *, prompts=None):
    spec = p.spec()
    parent = p.ROOT / "pivot-ledger.json"
    prior = preflight.read(parent)
    check(
        prior["spec"] == p.ledger.spec()
        and prior["selection"] == p.SITE == "38.attention",
        "prior",
    )
    lm, head, tok = base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(
        capture.file_hash(idx) == spec["index"] and len(lm.layers) == 40, "checkpoint"
    )
    index = preflight.check_index(preflight.read(idx))
    weights = ferry.verify(lm, source, index)
    layer = lm.layers[38]
    check(layer.ple is None, "residual")
    if layer.layer_type == "linear_attention":
        key = "linear_attn.out_proj"
        op = layer.linear_attn.out_proj
    else:
        key = "self_attn.o_proj"
        op = layer.self_attn.o_proj
    orig = pack_model.tensor(source, index, f"{preflight.PREFIX}38.{key}.weight")
    check(
        op.weight.cpu().equal(orig) and orig.dtype == op.weight.dtype == torch.bfloat16,
        "38 source",
    )
    weights["source38"] = ferry.edit.digest(orig)
    seq = p.p.encode(tok, p.layout(job)) if prompts is None else prompts(tok)
    trials = []
    for row in seq:
        b, rb = [base.batch(lm, x) for x in (row, row[-17:] + row[:-17])]
        trials.append(
            {
                "b": (b, rb),
                "states": {"clean": b.pop("initial").cpu()},
                "roll": rb.pop("initial").cpu(),
            }
        )
    tick = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = grid.Grid(st.raw_experts(source, index, i))
        for trial in trials:
            callback(layer, lm, head, i, trial)
        st.release(layer)
        st.progress(i, tick)
    out = {
        "job": job,
        "spec": spec,
        "prior": capture.file_hash(parent),
        "tokens": lab_plan.digest(seq),
        "weights": weights,
        "source": key,
        "permutation_layers": 40,
        "undo_layers": 2,
        "rows": [t["out"] for t in trials],
    }
    print("measured", job, round(time.monotonic() - tick, 2), flush=True)
    return out


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"port-{job}.json"
    spec = p.spec()
    check(
        dest.name == "pivot-386"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-port-inputs.json") == spec,
        "manifest",
    )
    out = compute(packed, source, job, step)
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
