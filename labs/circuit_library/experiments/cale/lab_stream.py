"""Layer-at-a-time paired choice scorer for the full and reduced text checkpoints."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cale import (
    full,
    pack_model,
    packed_runtime,
    preflight,
    protocol,
)
from experiments.cale import lab_plan as plan


class Experts(nn.Module):
    """Use the same grouped BF16 math for the baseline and every intervention."""

    def __init__(self, gu, down):
        super().__init__()
        self.gu, self.down = gu, down
        self.mask = self.meter = None
        self.observe_routes = None

    def forward(self, x, index, weights):
        from transformers.integrations.moe import (
            _grouped_linear,
            _unsort,
            _weighted_sum,
        )

        ordered, perm = index.flatten().sort()
        ends = torch.histc(
            ordered.int() if ordered.is_cuda else ordered.float(),
            bins=256,
            min=0,
            max=255,
        ).cumsum(0, dtype=torch.int32)
        k = index.shape[1]
        g, u = _grouped_linear(x[perm // k], self.gu, ends).chunk(2, -1)
        z = nn.functional.silu(g) * u
        if self.mask is not None:
            if self.mask.ndim == 2:
                z.mul_(self.mask[ordered])
            else:
                z.mul_(self.mask[perm // (k * self.length), ordered])
        if self.meter is not None:
            self.meter(z, ordered, perm, weights)
        y = _unsort(_grouped_linear(z, self.down, ends), perm)
        if self.observe_routes is not None:
            self.observe_routes(y.view(*index.shape, -1), index, weights)
        return _weighted_sum(y.view(*index.shape, -1), weights).to(x.dtype)


class Captured(Exception):
    pass


def prepare(lm, seq):
    """Get exact PLE ids, rotary values and masks from the installed decoder."""
    result = []

    def capture(_, args, kwargs):
        result.extend((args[0].cpu(), kwargs))
        raise Captured

    handle = lm.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        lm(input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False)
    except Captured:
        return result
    finally:
        handle.remove()
    raise RuntimeError("no decoder input")


def encode(tok, row):
    return tok.apply_chat_template(
        [{"role": "user", "content": plan.text(row)}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
        return_dict=False,
    )


def blocks(lm, tok, rows, batch):
    entries = sorted([(r, encode(tok, r)) for r in rows], key=lambda e: len(e[1]))
    for start in range(0, len(rows), batch):
        part = entries[start : start + batch]
        length = max(len(s) for _, s in part)
        x = torch.tensor([s + [0] * (length - len(s)) for _, s in part], device="cuda")
        h, kw = prepare(lm, x)
        yield {
            "x": x,
            "ids": [r["id"] for r, _ in part],
            "last": torch.tensor([len(s) - 1 for _, s in part], device="cuda"),
            "initial": h,
            "kw": kw,
        }


def meter(b, collector, z, ordered, perm, weights):
    length = b["x"].shape[1]
    pos = perm // weights.shape[1]
    norm = b["last"][pos // length] + 1
    v = z.float() * weights.flatten()[perm, None].float()
    v = v.square() * ((pos % length < norm) / norm / len(b["ids"]))[:, None]
    collector.index_add_(0, ordered.long(), v)


def forward(layer, b, h, mask=None, collector=None):
    from functools import partial

    ex = layer.mlp.experts
    ex.mask = mask
    ex.length = b["x"].shape[1]
    ex.meter = None if collector is None else partial(meter, b, collector)
    try:
        return layer(h.to("cuda"), **b["kw"])
    finally:
        ex.meter = ex.mask = None


def load_trunk(packed):
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info(0)[0] < 13.25 * 2**30:
        raise RuntimeError("one free 13.25 GiB slot required")
    torch.cuda.set_per_process_memory_fraction(
        12.75 * 2**30 / torch.cuda.mem_get_info(0)[1]
    )
    tok = preflight.check_tokenizer(packed)
    model, _ = packed_runtime.skeleton(packed)
    model.eval().requires_grad_(False)
    model.to("cuda")
    labels = [tok.encode(c, add_special_tokens=False) for c in plan.LETTERS]
    if any(len(x) != 1 for x in labels):
        raise ValueError("expected single-token choices")
    head = model.lm_head.weight[[x[0] for x in labels]].clone()
    model.lm_head = nn.Identity()
    return model.model.language_model, head, tok


def decode(lm, head, h, b):
    hidden = h[torch.arange(len(h), device=h.device), b["last"]].unsqueeze(1)
    p = nn.functional.linear(lm.hyper_connection_mixer(hidden), head).squeeze(1).float()
    if not torch.isfinite(p).all():
        raise ValueError("invalid scores")
    return dict(zip(b["ids"], p.cpu().tolist(), strict=True))


def raw_experts(source, index, i):
    return Experts(
        *(
            pack_model.tensor(source, index, preflight.expert_key(i, k)).cuda()
            for k in ("gate_up_proj", "down_proj")
        )
    )


def release(layer):
    layer.mlp.experts = nn.Identity()
    torch.cuda.empty_cache()


def progress(i, t):
    if i in (0, 1) or (i + 1) % 5 == 0:
        free = torch.cuda.mem_get_info(0)[0]
        print(
            "layer",
            i + 1,
            "elapsed",
            round(time.monotonic() - t, 1),
            "peak_GiB",
            round(torch.cuda.max_memory_allocated(0) / 2**30, 3),
            "free_MiB",
            free // 2**20,
            flush=True,
        )


def batch_state(blocks, names):
    return {name: [b["initial"] for b in blocks] for name in names}


def iterate(lm, head, layer, i, batches, state, name, mask, results):
    for j, b in enumerate(batches):
        m = mask(b) if callable(mask) else mask
        v = forward(layer, b, state[name][j], m)
        if i == 39:
            results[name].update(decode(lm, head, v, b))
            state[name][j] = None
        else:
            state[name][j] = v.cpu()


def check_result(results, rows):
    keys = {r["id"] for r in rows}
    if any(set(v) != keys for v in results.values()) or len(keys) != len(rows):
        raise ValueError("incomplete output")


def run(root, packed, source, shard, batch, smoke):
    t = time.monotonic()
    data = plan.check(root)
    names = plan.RULES["fixed"]
    n = plan.RULES["shards"]
    rows = [r for r in data if r["panel"] != "practice"][shard::n]
    if smoke:
        rows = rows[:batch]
    target = root / ("smoke.json" if smoke else f"fixed-{shard}.json")
    if target.exists():
        raise FileExistsError(target)
    masks = plan.masks(root)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    lm, head, tok = load_trunk(packed)
    samples = list(blocks(lm, tok, rows, batch))
    train = {}
    energy = {}
    if shard == 0:
        for g in plan.DOMAINS:
            practice = [r for r in data if r["panel"] == "practice" and r["group"] == g]
            train[g] = next(blocks(lm, tok, practice, 10))
            energy[g] = np.zeros(protocol.SHAPE, np.float32)
    print(
        "loaded",
        shard,
        len(rows),
        "batches",
        len(samples),
        "max_len",
        max(b["x"].size(1) for b in samples),
        flush=True,
    )
    state = batch_state(samples, names)
    results = {k: {} for k in names}
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = raw_experts(source, index, i)
        for name in names:
            mask = (
                None
                if name == "original"
                else torch.as_tensor(masks[name][i], device="cuda")
            )
            iterate(lm, head, layer, i, samples, state, name, mask, results)
        for group, b in train.items():
            collector = torch.zeros(protocol.SHAPE[1:], device="cuda")
            v = forward(
                layer,
                b,
                b["initial"],
                torch.as_tensor(masks["packed"][i], device="cuda"),
                collector,
            )
            energy[group][i] = collector.cpu().numpy()
            b["initial"] = v.cpu()
        release(layer)
        progress(i, t)
    check_result(results, rows)
    if energy and not smoke:
        if not all(np.isfinite(a).all() and a.max() > 0 for a in energy.values()):
            raise ValueError("invalid trace")
        np.savez(root / "energy.npz", **energy)
    full.dump(
        target,
        {
            "plan": plan.digest(preflight.read(root / "plan.json")),
            "seconds": time.monotonic() - t,
            "peak": torch.cuda.max_memory_allocated(),
            "scores": results,
        },
    )
    print("PASS", target, flush=True)


@torch.inference_mode()
def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("packed", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("shard", type=int, choices=[0, 1, 2])
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.root, a.packed, a.source, a.shard, a.batch, a.smoke)


if __name__ == "__main__":
    main()
