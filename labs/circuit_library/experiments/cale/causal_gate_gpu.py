"""Isolate the prefix, receiver, recurrent output and RMS-gate contributions."""

import argparse
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

from experiments.cale import causal_gate as plan
from experiments.cale import causal_heads_gpu as heads
from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def controls(z, mask, sets, site):
    """The source transfer is the same; only the intermediate tensor varies."""
    n, t = mask.shape
    active = plan.ARMS
    if site == "input":
        x = z.view(len(active), n, t, -1)
    else:
        x = z.view(len(active), n, t, 32, 128)
    data = dict(zip(active, x.unbind(), strict=True))
    result = []
    for name, value in data.items():
        if "-" not in name:
            result.append(value)
            continue
        verb, scope, path = name.split("-")
        source = data["question" if verb == "hold" else "base"]
        donor = data["base" if verb == "hold" else "question"]
        if site == "input":
            if path in ("prefix", "receiver"):
                region = mask if path == "receiver" else ~mask
                value = torch.where(region[..., None], donor, source)
        else:
            include = torch.zeros(32, dtype=torch.bool, device=z.device)
            include[sets[scope]] = True
            gate = (mask[..., None] & include)[..., None]
            if site in ("core", "gate") and path in ("both", site):
                value = torch.where(gate, donor, value)
            if site == "output":
                if path == "both":
                    check(
                        torch.equal(value, torch.where(gate, donor, source)),
                        "norm reconstruction",
                    )
                # For the hybrid input probes the outgoing effect is restricted to
                # the specified heads on the receiver, not all positions.
                value = torch.where(gate, value, source)
        result.append(value)
    return torch.stack(result).reshape_as(z)


def attach(attn, mask, sets, called):
    def inputs(module, args):
        called.append("input")
        return (controls(args[0], mask, sets, "input"), *args[1:])

    def norm(module, args):
        called.append("norm")
        return controls(args[0], mask, sets, "core"), controls(
            args[1], mask, sets, "gate"
        )

    def output(module, args):
        called.append("output")
        return (controls(args[0], mask, sets, "output"),)

    return [
        m.register_forward_pre_hook(fn)
        for m, fn in ((attn, inputs), (attn.norm, norm), (attn.out_proj, output))
    ]


@contextmanager
def gated(attn, mask, sets):
    called = []
    handles = attach(attn, mask, sets, called)
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
    check(called == ["input", "norm", "output"], "missed hook")


@torch.inference_mode()
def run(
    out,
    packed,
    source,
    shard,
    *,
    experiment=plan,
    intervention=gated,
    prepare_region=None,
    diagnostics=None,
    build_batches=heads.batches,
    launch=heads.launch,
    downstream=None,
    fork_layer=20,
    branch_hook=None,
):
    if branch_hook is not None:
        check(intervention is None and downstream is None, "overlapping hooks")
    check(
        fork_layer == 20
        or (22 <= fork_layer <= 39 and downstream is not None and intervention is None),
        "incompatible branch point",
    )
    start = time.monotonic()
    rules = experiment.contract()
    path = out / f"part-{shard}.json"
    check(
        not path.exists() and preflight.read(out / "rules.json") == rules,
        "wrong output",
    )
    chosen = preflight.read(
        out.parent / experiment.weight.heads.NAME / "selection.json"
    )
    sets = experiment.weight.subsets(chosen)
    rows = [r for r in experiment.rows() if r["block"] % 3 == int(shard)]
    lm, head, tok = st.load_trunk(packed)
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    rows, batches = build_batches(rows, lm, tok, "test")
    state = st.batch_state(batches, ["base"])
    scores = {k: {} for k in experiment.ARMS}
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, idx, i)
        if i < fork_layer:
            st.iterate(lm, head, layer, i, batches, state, "base", None, scores)
            if i == fork_layer - 1:
                joint = [
                    launch(h, b, lm, experiment.ARMS)
                    for h, b in zip(state.pop("base"), batches, strict=True)
                ]
        else:
            for b, orig in zip(joint, batches, strict=True):
                hooks = (
                    intervention(
                        layer.linear_attn,
                        b["mask"]
                        if prepare_region is None
                        else prepare_region(b["mask"], orig, tok),
                        sets,
                    )
                    if i == 21 and branch_hook is None
                    else nullcontext()
                )
                if i > 21 and downstream is not None:
                    hooks = downstream(layer, i, orig)
                if branch_hook is not None:
                    hooks = branch_hook(layer, i, orig)
                with hooks:
                    y = st.forward(layer, b, b["h"])
                parts = dict(
                    zip(experiment.ARMS, y.chunk(len(experiment.ARMS)), strict=True)
                )
                check(torch.equal(parts["base"], parts["noop"]), f"no-op drift {i}")
                if i == 20:
                    for k, v in parts.items():
                        if "-" in k:
                            check(
                                torch.equal(
                                    v,
                                    parts[
                                        "question" if k.startswith("hold-") else "base"
                                    ],
                                ),
                                "early transfer",
                            )
                b["h"] = y.cpu() if i < 39 else None
                if i == 39:
                    for k, v in parts.items():
                        scores[k].update(st.decode(lm, head, v, orig))
                del parts, y
        st.release(layer)
        st.progress(i, start)
    st.check_result(scores, rows)
    full.dump(
        path,
        {
            "rows": lab_plan.digest(rows),
            "rules": lab_plan.digest(rules),
            "scores": scores,
            **({"diagnostics": diagnostics} if diagnostics is not None else {}),
            "heads": sets,
            "seconds": time.monotonic() - start,
            "peak": torch.cuda.max_memory_allocated(),
        },
    )
    print("verified", shard, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("out", "packed", "source"):
        parser.add_argument(k, type=Path)
    parser.add_argument("shard", choices=plan.weight.order.SHARDS)
    run(**vars(parser.parse_args()))
