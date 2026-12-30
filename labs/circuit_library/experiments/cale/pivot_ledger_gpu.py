"""One-addend swaps with every other write frozen, retaining native addition order."""

import json
import time
from contextlib import ExitStack

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_atlas_gpu as grid
from experiments.cale import pivot_carry_gpu as carry
from experiments.cale import pivot_duet_gpu as duet
from experiments.cale import pivot_ferry_gpu as ferry
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_ledger as p
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_quill_gpu as capture
from experiments.cale.causal_stats import check


def take(layer, b, h, final):
    buf = {}

    def ple(_, args, out):
        buf["ple"] = out[:, -1].clone()

    def attn_gain(_, args, out):
        buf["start"] = out[1][:, -1].clone()
        buf["gain"] = out[2]
        check(args[0][:, -1].equal(out[1][:, -1]), "attention prior")

    def attn(_, args, out):
        y = out[0] if isinstance(out, tuple) else out
        buf["attention"] = carry.write(y, buf["gain"]).contiguous()

    def mlp_gain(_, args, out):
        buf["before"] = out[1][:, -1].clone()
        buf["gain"] = out[2]

    def mlp(_, args, out):
        buf["mlp"] = carry.write(out, buf["gain"]).contiguous()

    module = (
        layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    )
    with ExitStack() as stack:
        if layer.ple is not None:
            stack.enter_context(layer.ple.register_forward_hook(ple))
        for mod, fn in [
            (layer.attn_hyper_connection, attn_gain),
            (module, attn),
            (layer.mlp_hyper_connection, mlp_gain),
            (layer.mlp, mlp),
        ]:
            stack.enter_context(mod.register_forward_hook(fn))
        if final:
            y, _, parts = duet.collect(layer, b, h)
            buf["gate"] = parts["gate"][:, 241].clone()
        else:
            y = st.forward(layer, b, h)
    expected = h[:, -1].cuda()
    if "ple" in buf:
        expected = expected + buf["ple"]
    check(expected.equal(buf["start"]), "pre-attention operand")
    check((buf["start"] + buf["attention"]).equal(buf["before"]), "attention write")
    check((buf["before"] + buf["mlp"]).equal(y[:, -1]), "mlp write")
    del buf["gain"]
    return y, buf


def gate(layer, states):
    # Rebuild exactly 64*64 rows, each row independently. Padding is never scored.
    count = len(states)
    x = states.new_zeros((64, 64, 8192))
    x[:count] = states
    mixed, _, _ = layer.mlp_hyper_connection(x)
    mlp = layer.mlp.shared_expert
    z = mlp.act_fn(mlp.gate_proj(mixed.flatten(0, 1)))
    return z.view(64, 64, -1)[:count, :, 241].clone()


def replay(initial, writes, peer):
    # initial is common to both orders. The rows at the end recover the clean and donor runs.
    n = len(writes)
    states = initial[None].expand(n + 2, -1, -1).clone()
    for i, w in enumerate(writes):
        changed = states[[i, -1]] + w[peer]
        states.add_(w)
        states[[i, -1]] = changed
    return states


def scan(layer, trial, buf):
    peer = torch.arange(64, device="cuda") ^ 1
    writes = torch.stack(trial["writes"]).cuda()
    check(len(writes) == len(p.WRITES), "count")
    start = trial["initial"].cuda()
    check(start.equal(start[peer]), "common start")
    states = replay(start, writes, peer)
    check(
        states[-2].equal(buf["before"]) and states[-1].equal(buf["before"][peer]),
        "residual replay",
    )
    got = torch.cat([gate(layer, x) for x in states.split(64)])
    clean = buf["gate"]
    check(got[-2].equal(clean) and got[-1].equal(clean[peer]), "gate replay")
    d = clean[peer].float() - clean.float()
    change = got[:-2].float() - clean.float()
    step = (states[:-2].float() - states[-2].float()).norm(dim=-1)
    return {
        "energy": d.square().tolist(),
        "signed": (d * change).tolist(),
        "changed": change.square().tolist(),
        "step": step.tolist(),
    }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"ledger-{job}.json"
    spec = p.spec()
    check(
        dest.name == "pivot-385"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-ledger-inputs.json") == spec,
        "destination",
    )
    prior = preflight.read(p.ROOT / f"pivot-384/ferry-{job}.json")
    lm, head, tok = base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(capture.file_hash(idx) == spec["index"] and len(lm.layers) == 40, "index")
    index = preflight.check_index(preflight.read(idx))
    layout = p.f.layout(job)
    seq = p.f.p.encode(tok, layout)
    check(
        prior["tokens"] == lab_plan.digest(seq)
        and prior["spec"] == p.f.spec()
        and prior["weights"] == ferry.verify(lm, source, index),
        "prior",
    )
    trials = []
    for row in seq:
        b = base.batch(lm, row)
        h = b.pop("initial").cpu()
        trials.append({"b": b, "h": h, "initial": h[:, -1].clone(), "writes": []})
    tick = time.monotonic()
    rows = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = grid.Grid(st.raw_experts(source, index, i))
        for t, ref in zip(trials, prior["rows"], strict=True):
            y, buf = take(layer, t["b"], t["h"], i == 39)
            check(("ple" in buf) == (i == 1), "PLE layer")
            if i == 1:
                t["writes"].append(buf["ple"].cpu())
            t["writes"].append(buf["attention"].cpu())
            if i < 39:
                t["writes"].append(buf["mlp"].cpu())
                t["h"] = y.cpu()
            else:
                check(
                    base.output(lm, head, y, t["b"]) == ref["scores"]["clean"],
                    "prior output",
                )
                data = scan(layer, t, buf)
                check(
                    data["energy"] == [v[0] for v in ref["movement"]["clean"]],
                    "prior energy",
                )
                rows.append(data)
            del y, buf
        st.release(layer)
        st.progress(i, tick)
    data = {
        "job": job,
        "spec": spec,
        "prior": capture.file_hash(p.ROOT / f"pivot-384/ferry-{job}.json"),
        "tokens": lab_plan.digest(seq),
        "replay": True,
        "rows": rows,
    }
    full.atomic(path, json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
