"""Causal controls for grouped expert arithmetic, retaining all original non-MoE paths."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import batch_trace as t
from experiments.cale import companions_gpu as inputs
from experiments.cale import companions_plan as c
from experiments.cale import drift_plan as p
from experiments.cale import full, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check

N = t.LENGTH


def histogram(index):
    # Discard peer identity, assignment order, and values before the counterfactual.
    return torch.bincount(index[N:].flatten(), minlength=256)


def replay(ex, args, counts):
    x, index, w = args[:3]
    if counts is None:
        return ex.forward(x[:N], index[:N], w[:N])
    length = index[N:].numel()
    labels = torch.repeat_interleave(
        torch.arange(len(counts), device=index.device, dtype=index.dtype),
        counts,
        output_size=length,
    )
    routes = index.clone()
    routes[N:] = labels.view_as(index[N:])
    data = x.clone()
    data[N:] = 0
    weights = w.clone()
    weights[N:] = 0
    # Calling forward directly avoids entering the capture hook a second time.
    return ex.forward(data, routes, weights)[:N]


def policy(mode, layer, ex, counts, own, other):
    if mode in ("zero", "undo"):
        if layer != 0:
            return None
        return lambda _: [other] if mode == "zero" else [other, own]
    if mode == "later" and layer == 0:
        return None
    if mode == "alone":
        return lambda args: [replay(ex, args, None)]
    check(mode in ("all", "later", "back"), "unknown mode")
    return lambda args: [
        replay(ex, args, h) for h in (counts if mode == "back" else counts[:1])
    ]


def create(lm, ids, layout, x):
    pair = [inputs.make(lm, ids, layout[x + y]) for y in "03"]
    check(torch.equal(pair[0]["x"][0], pair[1]["x"][0]), "not the same target")
    return {
        "pair": pair,
        "h": [{mode: b["h"] for mode in p.MODES} for b in pair],
        "comparisons": [],
        "loads": [],
    }


def step(layer, no, state):
    pair, h = state["pair"], state["h"]
    ex = layer.mlp.experts
    native = [
        t.execute(layer, b | {"h": side["native"]})
        for b, side in zip(pair, h, strict=True)
    ]
    counts = [histogram(args[1]) for _, args in native]
    state["loads"].append((counts[0] - counts[1]).abs().sum())
    if no == 0:
        state["diagnosis"] = t.diagnosis(ex, native[0][1], native[1][1], True)
    full_states = []
    for i, b in enumerate(pair):
        orig, args = native[i]
        dest, donor = native[1 - i]
        current = {"native": orig}
        for mode in p.MODES[1:]:
            override = policy(
                mode, no, ex, [counts[1 - i], counts[i]], args[3][:N], donor[3][:N]
            )
            item = b | {"h": h[i][mode]}
            if override is None:
                value = st.forward(layer, b, item["h"])
            else:
                value, _ = t.execute(layer, item, override)
            if no == 0:
                check(torch.equal(value[1:], orig[1:]), "peer spill at first step")
                if mode in ("zero", "undo", "later"):
                    check(
                        torch.equal(value[0], (dest if mode == "zero" else orig)[0]),
                        "layer zero",
                    )
            current[mode] = value
        full_states.append(current)
    flags = []
    for i, values in enumerate(full_states):
        for mode in p.MODES:
            out = values[mode]
            flags.extend(
                [
                    (out[0] != z[0]).any()
                    for z in (native[i][0], native[1 - i][0], full_states[1 - i][mode])
                ]
            )
            if mode == "undo":
                check(torch.equal(out, native[i][0]), "restoration")
            h[i][mode] = out.cpu()
    state["comparisons"].append(torch.stack(flags))


def finish(lm, head, state, expected, x):
    scores = {}
    for i, y in enumerate("03"):
        side = p.SIDES[i]
        out = {}
        for mode, h in state["h"][i].items():
            values = st.decode(lm, head, h.cuda(), state["pair"][i])
            if mode in ("native", "undo"):
                check([values[j] for j in range(8)] == expected[x + y], "replay score")
            out[mode] = values[0]
        scores[side] = out
    flags = torch.stack(state["comparisons"]).view(40, 2, len(p.MODES), 3)
    masks = (
        (flags.long() * (1 << torch.arange(40, device=flags.device)).view(40, 1, 1, 1))
        .sum(0)
        .tolist()
    )
    return {
        "scores": scores,
        "loads": torch.stack(state["loads"]).tolist(),
        "different": {
            s: dict(zip(p.MODES, values, strict=True))
            for s, values in zip(p.SIDES, masks, strict=True)
        },
        "trace": state["diagnosis"],
    }


@torch.inference_mode()
def run(folder, packed, source, job, smoke=False):
    start = time.monotonic()
    dst = folder / f"drift-{job}.json"
    check(smoke or not dst.exists(), "existing file")
    lm, head, tok = st.load_trunk(packed)
    parent, rows, ids = t.source_data(folder, job, tok)
    meta = p.contract(parent)
    indices = meta["blocks"][:1] if smoke else meta["blocks"]
    states = [
        {x: create(lm, ids, c.layouts(rows, b), x) for x in p.TARGETS} for b in indices
    ]
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    check(len(lm.layers) == 40, "layer count")
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        for record in states:
            for state in record.values():
                step(layer, i, state)
        st.release(layer)
        st.progress(i, start)
    results = [
        {x: finish(lm, head, record[x], parent["scores"][i], x) for x in p.TARGETS}
        for i, record in enumerate(states)
    ]
    if smoke:
        for x, r in results[0].items():
            print(x, json.dumps({k: r[k] for k in ("scores", "different")}))
    else:
        full.atomic(
            dst,
            json.dumps(
                meta | {"results": results}, allow_nan=False, separators=(",", ":")
            )
            + "\n",
        )
    print("drift", meta["seed"], job, "smoke" if smoke else "complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        cli.add_argument(key, type=Path)
    cli.add_argument("job", type=int, choices=range(3))
    cli.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
