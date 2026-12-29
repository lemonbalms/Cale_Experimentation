"""Paired BF16 reruns under varied companions, including a batch-of-one reference."""

import argparse
from pathlib import Path

import torch

from experiments.cale import companions_plan as c
from experiments.cale import full, lab_plan, preflight, relay_runtime, tandem_gpu
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def make(lm, ids, indices):
    x = torch.tensor([ids[i] for i in indices], device="cuda")
    check(x.shape == (len(indices), 95), "diagnostic only")
    h, kw = st.prepare(lm, x)
    return {
        "x": x,
        "kw": kw,
        "h": h,
        "ids": list(range(len(x))),
        "last": torch.full((len(x),), 94, dtype=torch.long, device="cuda"),
    }


def compare(a, b):
    stats = {}
    for name in c.PROBES:
        x = a[name][0]
        y = b[name][0]
        check(x.shape == y.shape and x.shape[0] == 95, "trace shape")
        diff = (x.float() - y.float()).abs().reshape(95, -1).amax(-1)
        if torch.count_nonzero(diff):
            stats[name] = {
                "positions": (torch.where(diff > 0)[0] - 95).tolist(),
                "peak": float(diff.max()),
            }
    check("out" in stats and "in" not in stats, "not initial divergence")
    return stats


def step(layer, batches, layer_no, records):
    consumed = set()
    for x in ("0", "3"):
        names = [x + "0", x + "3"]
        if x in records:
            continue
        a, b = (batches[k] for k in names)
        check(
            torch.equal(a["x"][0], b["x"][0]) and torch.equal(a["h"][0], b["h"][0]),
            "early drift",
        )
        za, aa = tandem_gpu.probe(layer, a, a["h"])
        zb, ab = tandem_gpu.probe(layer, b, b["h"])
        if not torch.equal(za[0], zb[0]):
            records[x] = {"layer": layer_no, "changed": compare(aa, ab)}
        a["h"] = za.cpu()
        b["h"] = zb.cpu()
        del za, zb, aa, ab
        consumed.update(names)
    for name, b in batches.items():
        if name not in consumed:
            b["h"] = st.forward(layer, b, b["h"]).cpu()


@torch.inference_mode()
def run(folder, packed, source, job, smoke=False):
    seed = c.p.verify(folder)
    dst = folder / f"companions-{job}.json"
    check(not dst.exists() or smoke, "existing trials")
    ref = preflight.read(folder / f"plain-{job}.json")
    lm, head, tok = st.load_trunk(packed)
    rows, ids, info = c.p.batch_inputs(seed, tok)
    check(
        info == ref["input"] and lab_plan.digest(info) == c.p.INPUTS[seed],
        "input drift",
    )
    meta = c.contract(rows, ref, job)
    indices = meta["blocks"][:1] if smoke else meta["blocks"]
    layouts = [c.layouts(rows, b) for b in indices]
    states = [
        {name: make(lm, ids, ix) for name, ix in layout.items()} for layout in layouts
    ]
    records = [{} for _ in states]
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        for batches, record in zip(states, records, strict=True):
            step(layer, batches, i, record)
        st.release(layer)
        if i % 10 == 9:
            print("through", i, flush=True)
    all_scores = []
    for layout, batches in zip(layouts, states, strict=True):
        scores = {}
        for name, b in batches.items():
            z = st.decode(lm, head, b["h"].cuda(), b)
            scores[name] = [z[k] for k in range(len(b["x"]))]
        for name in c.REPLAY:
            expected = [ref["scores"][rows[i]["id"]] for i in layout[name]]
            check(scores[name] == expected, "exact reference mismatch")
        all_scores.append(scores)
    if not smoke:
        full.dump(dst, meta | {"scores": all_scores, "first_change": records})
    print("companions", seed, job, "smoke" if smoke else "complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        cli.add_argument(key, type=Path)
    cli.add_argument("job", type=int, choices=range(3))
    cli.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
