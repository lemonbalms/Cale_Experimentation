"""Reconstruct gated value heads, then hold and send them at the readout positions."""

import argparse
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.cale import causal_bridge_gpu as bridge
from experiments.cale import causal_heads as p
from experiments.cale import causal_order_gpu as order
from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def split_outputs(x, w, heads=p.HEADS):
    check(
        w.ndim == 2 and x.shape[-1] == w.shape[1] and w.shape[1] % heads == 0,
        "head shape",
    )
    flat = x.float().reshape(-1, heads, w.shape[1] // heads)
    blocks = w.float().reshape(w.shape[0], heads, -1)
    parts = torch.bmm(flat.transpose(0, 1), blocks.permute(1, 2, 0))
    direct = F.linear(flat.flatten(1), w.float())
    error = (parts.sum(0) - direct).norm() / direct.norm().clamp_min(1.0e-30)
    check(
        error < 1.0e-5 and torch.isfinite(parts).all(),
        "head sum does not reconstruct output",
    )
    return parts, float(error)


def replace_input(z, names, groups, mask):
    b, t = mask.shape
    check(z.shape == (len(names) * b, t, p.HEADS * p.WIDTH), "input shape")
    parts = dict(
        zip(names, z.reshape(len(names), b, t, p.HEADS, p.WIDTH).unbind(), strict=True)
    )
    output = []
    for name, orig in parts.items():
        if "-" not in name:
            output.append(orig)
            continue
        action, g = name.split("-")
        source = parts["base" if action == "hold" else "question"]
        gate = torch.zeros(p.HEADS, dtype=torch.bool, device=z.device)
        gate[groups[g]] = True
        output.append(torch.where((mask[:, :, None] & gate)[..., None], source, orig))
    return torch.cat(output, dim=0).reshape_as(z)


def equal_norm(source, candidate, control, mask):
    dims = (1, 2)
    a = (candidate.float() - source.float()) * mask[..., None]
    b = (control.float() - source.float()) * mask[..., None]
    n = b.norm(dim=dims, keepdim=True)
    check((n > 0).all(), "zero control signal")
    scale = a.norm(dim=dims, keepdim=True) / n
    adjusted = (source.float() + b * scale).to(source.dtype)
    actual = (adjusted.float() - source.float()).norm(dim=dims)
    relative = (actual / a.norm(dim=dims) - 1).abs().max()
    check(torch.isfinite(relative) and relative < 0.05, "unmatched norm")
    return adjusted, scale.flatten().tolist(), float(relative)


def hooks(names, groups, mask, log):
    def patch(m, args):
        x = args[0]
        check(m.bias is None, "unexpected bias")
        b = len(mask)
        parts, err = split_outputs(x[: 2 * b][mask.repeat(2, 1)], m.weight)
        a, c = parts.chunk(2, dim=1)
        log["error"] = err
        log["power"] = (a.square() + c.square()).mean((1, 2)).mul(0.5).tolist()
        log["movement"] = (c - a).square().mean((1, 2)).tolist()
        return (replace_input(x, names, groups, mask),)

    def verify(m, args, out):
        check(torch.equal(out, F.linear(args[0], m.weight)), "projection replay")
        parts = dict(zip(names, out.chunk(len(names)), strict=True))
        for action, ref, source in (
            ("hold", "base", "question"),
            ("send", "question", "base"),
        ):
            whole = parts[f"{action}-all"]
            check(
                torch.equal(whole[mask], parts[ref][mask])
                and torch.equal(whole[~mask], parts[source][~mask]),
                "whole transfer failed",
            )
            if "normalized" in groups:
                val, ratio, err = equal_norm(
                    parts[source],
                    parts[f"{action}-chosen"],
                    parts[f"{action}-control"],
                    mask,
                )
                parts[f"{action}-normalized"] = val
                log[action + "_scale"] = ratio
                log[action + "_err"] = err
        return torch.cat(list(parts.values())) if "normalized" in groups else out

    return patch, verify


def batches(rows, lm, tok, phase):
    aligned = p.order.locate(rows, lambda r: st.encode(tok, r))
    use = [r for r in rows if phase == "test" or r["u"] == 1]
    public = [{k: r[k] for k in ("id", "question", "options")} for r in use]
    width = 4 if phase == "test" else 2
    blocks = list(st.blocks(lm, tok, public, width))
    for b in blocks:
        q = aligned[b["ids"][0]]
        check(
            q["ids"][:width] == b["ids"] and q["length"] == b["x"].shape[1],
            "wrong quartet",
        )
        b["spans"] = torch.tensor([q["bounds"]] * width)
    return use, blocks


def launch(h, b, lm, names):
    region = order.sites(b["spans"], h.shape[1])["question"]
    swapped = bridge.merge(h, h[torch.arange(len(h)) ^ 1], region)
    copies = []
    for name in names:
        if name in ("ignored", "double"):
            flip = 2 if name == "ignored" else 3
            copies.append(bridge.merge(h, h[torch.arange(len(h)) ^ flip], region))
        else:
            copies.append(
                swapped if name == "question" or name.startswith("hold-") else h
            )
    x = b["x"].repeat((len(names), 1))
    return {
        "x": x,
        "kw": st.prepare(lm, x)[1],
        "h": torch.cat(copies),
        "mask": bridge.regions(b["spans"][:, 4], b["last"].cpu(), h.shape[1]).cuda(),
    }


def step(layer, b, i, names, groups, log):
    handlers = []
    if i == 21:
        attn = layer.linear_attn
        check(
            (attn.num_v_heads, attn.head_v_dim) == (p.HEADS, p.WIDTH),
            "incorrect head layout",
        )
        pre, post = hooks(names, groups, b["mask"], log)
        handlers = [
            attn.out_proj.register_forward_pre_hook(pre),
            attn.out_proj.register_forward_hook(post),
        ]
    try:
        y = st.forward(layer, b, b["h"])
    finally:
        for handle in handlers:
            handle.remove()
    parts = dict(zip(names, y.chunk(len(names)), strict=True))
    check(torch.equal(parts["base"], parts["noop"]), f"no-op drift {i}")
    if i == 20:
        for k in names:
            if "-" in k:
                check(
                    torch.equal(
                        parts[k], parts["question" if k.startswith("hold-") else "base"]
                    ),
                    "early intervention",
                )
    b["h"] = y.cpu() if i < 39 else None
    return parts if i == 39 else None


@torch.inference_mode()
def run(out, packed, source, phase, shard):
    start = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    rules = p.contract()
    path = out / f"{phase}-{shard}.json"
    check(
        not path.exists() and preflight.read(out / "rules.json") == rules,
        "wrong protocol",
    )
    lock = preflight.read(out / "selection.json") if phase == "test" else None
    groups = p.interventions(lock)
    names = p.arms(groups)
    rows = [r for r in p.rows(phase) if r["block"] % 3 == int(shard)]
    lm, head, tok = st.load_trunk(packed)
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    use, blocks = batches(rows, lm, tok, phase)
    state = st.batch_state(blocks, ["base"])
    scores = {k: {} for k in names}
    logs = {b["ids"][0]: {} for b in blocks}
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, idx, i)
        if i <= 19:
            st.iterate(lm, head, layer, i, blocks, state, "base", None, scores)
            if i == 19:
                joint = [
                    launch(h, b, lm, names)
                    for h, b in zip(state.pop("base"), blocks, strict=True)
                ]
        else:
            for b, orig in zip(joint, blocks, strict=True):
                parts = step(layer, b, i, names, groups, logs[orig["ids"][0]])
                if i == 39:
                    for k, v in parts.items():
                        scores[k].update(st.decode(lm, head, v, orig))
            if i == 21:
                print(
                    "projection verified",
                    max(q["error"] for q in logs.values()),
                    flush=True,
                )
        st.release(layer)
        st.progress(i, start)
    st.check_result(scores, use)
    full.dump(
        path,
        {
            "rules": lab_plan.digest(rules),
            "rows": lab_plan.digest(use),
            "lock": lab_plan.digest(lock),
            "groups": groups,
            "logs": logs,
            "scores": scores,
            "seconds": time.monotonic() - start,
            "peak": torch.cuda.max_memory_allocated(),
        },
    )
    print("verified", phase, shard, len(use), len(names), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("out", "packed", "source"):
        parser.add_argument(k, type=Path)
    parser.add_argument("phase", choices=p.PHASES)
    parser.add_argument("shard", choices=p.order.SHARDS)
    run(**vars(parser.parse_args()))
