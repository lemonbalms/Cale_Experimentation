"""Stages 10 and 12–14. Dynamic routing, mixed precision and an adapted recipient."""

import argparse
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import (
    full,
)
from experiments.cale import lab_adapt as adapt
from experiments.cale import lab_plan as plan
from experiments.cale import lab_quant as quant
from experiments.cale import lab_stream as stream


def install_adapter(layer, i, weights):
    if not hasattr(layer, "self_attn"):
        return 0
    count = 0
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        stem = (
            f"base_model.model.model.language_model.layers.{i}.self_attn.{name}.lora_"
        )
        a, b = [weights.pop(stem + k + ".weight").float().cuda() for k in "AB"]
        w = getattr(layer.self_attn, name).weight
        if (b.shape[0], a.shape[1]) != w.shape or a.shape[0] != 32 or b.shape[1] != 32:
            raise ValueError("recipient shape mismatch")
        merged = (w.float() + 2.0 * (b @ a)).bfloat16()
        if not torch.isfinite(merged).all() or torch.equal(merged, w):
            raise ValueError("ineffective adapter")
        w.copy_(merged)
        count += 1
    return count


def export_layer(dest, i, bundle, high):
    dest.mkdir(exist_ok=True, mode=0o700)
    result = dest / f"experts-{i:02}.safetensors"
    data = {k: v.cpu() for k, v in quant.encode(bundle, high).items()}
    if not result.exists():
        tmp = result.with_suffix(".partial")
        save_file(data, tmp)
        tmp.replace(result)
    disk = load_file(result)
    if disk.keys() != data.keys() or any(
        not torch.equal(disk[k], v) for k, v in data.items()
    ):
        raise ValueError("packed readback failed")


def dense():
    shape = (256, 512, 2048)
    return stream.Experts(
        torch.zeros(256, 1024, 2048, device="cuda", dtype=torch.bfloat16),
        torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
        .transpose(1, 2)
        .contiguous(),
    )


def apply_rows(ex, bundle, where=None):
    ids = bundle["index"].long()
    where = slice(None) if where is None else where
    e, c = ids[where] // 512, ids[where] % 512
    ex.gu[e, c] = bundle["gate"][where]
    ex.gu[e, c + 512] = bundle["up"][where]
    ex.down.transpose(1, 2)[e, c] = bundle["down"][where]


def route_masks(routes, ms, random=False):
    def lookup(b):
        names = [routes[k] for k in b["ids"]]
        return torch.stack(
            [ms["random-" + k if random and k != "packed" else k] for k in names]
        )

    return lookup


def run(root, packed, shard, batch):
    t = time.monotonic()
    data = plan.check(root)
    config, masks = adapt.verify(root)
    routes = config["routes"]
    if routes != adapt.routing(data):
        raise ValueError("routing changed")
    names = config["conditions"]
    rows = [r for r in data if r["panel"] != "practice"][shard::3]
    out = root / f"next-{shard}.json"
    if out.exists():
        raise FileExistsError(out)
    lm, head, tok = stream.load_trunk(packed)
    lut = quant.Table(root / "table")
    path = root / "recipient-adapter"
    adapt.adapter_files(path)
    weights = load_file(path / "adapter_model.safetensors")
    merged = 0
    batches = list(stream.blocks(lm, tok, rows, batch))
    state = stream.batch_state(batches, names)
    results = {k: {} for k in names}
    print("start", len(rows), names, flush=True)
    for i, layer in enumerate(lm.layers):

        def measure(label, mask=None, i=i, layer=layer):
            stream.iterate(lm, head, layer, i, batches, state, label, mask, results)

        ms = {k: torch.as_tensor(a[i], device="cuda") for k, a in masks.items()}
        bundle = load_file(packed / f"experts-{i:02}.safetensors", device="cuda:0")
        ix = bundle["index"].long()
        if not torch.equal(ix, ms["packed"].flatten().nonzero().flatten()):
            raise ValueError("unexpected donor checkpoint")
        layer.mlp.experts = dense()
        ex = layer.mlp.experts
        apply_rows(ex, bundle)
        for g in ("logic", "code"):
            measure(g, ms[g])
        by_input = route_masks(routes, ms)
        measure("route", by_input)
        measure("matched", route_masks(routes, ms, True))
        high = ms["high"].flatten()[ix]
        if shard == 0:
            export_layer(root / "standalone", i, bundle, high)
        # The two groups share integer scales only along each vector, never across channels.
        low = quant.decode(quant.encode(bundle, torch.zeros_like(high)))
        apply_rows(ex, low)
        measure("int8")
        if i == 1:
            ple = layer.ple.ple_embedding
            original = ple.ngram_embedding
            ple.ngram_embedding = lut
        measure("int8_table")
        apply_rows(ex, bundle, high)
        measure("mixed_table")
        measure("route_table", by_input)
        if i == 1:
            ple.ngram_embedding = original
        measure("mixed")
        # All remaining conditions use the same recipient. Only the attention projections change.
        merged += install_adapter(layer, i, weights)
        apply_rows(ex, low, high)
        measure("adapted_packed")
        measure("recipient", ms["core"])
        donor = ms["math"] & ~ms["core"]
        placebo = ms["random-math"] & ~ms["core"]
        if not torch.equal(donor.sum(1), placebo.sum(1)):
            raise ValueError("unmatched transfer budget")
        # Install the unquantized gate, up and down rows in the reduced recipient.
        selected = donor.flatten()[ix]
        apply_rows(ex, bundle, selected)
        measure("transplant", ms["math"])
        apply_rows(ex, low, selected)
        apply_rows(ex, bundle, placebo.flatten()[ix])
        measure("placebo", ms["random-math"])
        del ex, bundle, low, ix, ms, by_input
        stream.release(layer)
        stream.progress(i, t)
    if weights or merged != 40:
        raise ValueError("incomplete adapter")
    stream.check_result(results, rows)
    full.dump(
        out,
        {
            "plan": plan.digest(config),
            "seconds": time.monotonic() - t,
            "peak": torch.cuda.max_memory_allocated(),
            "merged": merged,
            "scores": results,
        },
    )
    print("PASS", out, flush=True)


@torch.inference_mode()
def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("packed", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("shard", type=int, choices=[0, 1, 2])
    p.add_argument("--batch", type=int, default=24)
    a = p.parse_args()
    run(a.root, a.packed, a.shard, a.batch)


if __name__ == "__main__":
    main()
