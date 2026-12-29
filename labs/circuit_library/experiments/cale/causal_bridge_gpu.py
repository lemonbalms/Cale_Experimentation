"""Test transmission from question to options by clamping and replaying attention."""

import argparse
import time
from pathlib import Path

import torch

from experiments.cale import causal_bridge as plan
from experiments.cale import causal_layout_gpu as layout
from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def regions(edge, last, length):
    pos = torch.arange(length, device=edge.device)[None, :]
    return (pos >= edge[:, None]) & (pos <= last[:, None])


def merge(current, donor, mask):
    return torch.where(
        mask.view(*mask.shape, *([1] * (current.ndim - 2))), donor, current
    )


def joint_hook(mask, linear, mlp=False, branches=plan.ARMS[:-1]):
    """Co-batch all branches to keep the grouped expert matrix shapes identical."""

    def transfer(module, inputs, out):
        z = out[0] if isinstance(out, tuple) else out
        check(
            z.shape[0] == len(mask) * len(branches) and z.shape[1] == mask.shape[1],
            "bad branch shape",
        )
        pieces = dict(zip(branches, z.chunk(len(branches)), strict=True))
        if mlp:
            pieces["hold_mlp"] = merge(pieces["hold_mlp"], pieces["base"], mask)
        else:
            for name in ("hold", "hold_linear" if linear else "hold_full"):
                if name in pieces:
                    pieces[name] = merge(pieces[name], pieces["base"], mask)
            pieces["send"] = merge(pieces["send"], pieces["question"], mask)
        changed = torch.cat(list(pieces.values()))
        return (changed, *out[1:]) if isinstance(out, tuple) else changed

    return transfer


def intervene(layer, b, state, j, mask, branches=plan.ARMS[:-1]):
    linear = layer.layer_type == "linear_attention"
    attn = layer.linear_attn if linear else layer.self_attn
    check(tuple(state) == branches, "unexpected order")
    handlers = [attn.register_forward_hook(joint_hook(mask, linear, branches=branches))]
    if "hold_mlp" in branches:
        handlers.append(
            layer.mlp.register_forward_hook(
                joint_hook(mask, linear, mlp=True, branches=branches)
            )
        )
    try:
        h = torch.cat([state[k][j] for k in state])
        pieces = st.forward(layer, b, h).cpu().chunk(len(branches))
        for k, x in zip(state, pieces, strict=True):
            state[k][j] = x
    finally:
        for handle in handlers:
            handle.remove()


def stitch(state, j, mask):
    a, q, c, s = (state[k][j] for k in ("base", "question", "hold", "send"))
    check(
        torch.equal(c[mask], a[mask]) and torch.equal(s[mask], q[mask]),
        "path boundary mismatch",
    )
    restored = merge(c, s, mask)
    check(torch.equal(restored, q), "boundary replay")
    return restored


@torch.inference_mode()
def run(out, packed, source, group):
    start = time.monotonic()
    rules = plan.contract()
    check(preflight.read(out / "rules.json") == rules, "different design")
    path = out / f"{group}.json"
    check(not path.exists(), "already run")
    rows = [r for r in plan.items() if r["group"] == group]
    lm, head, tok = st.load_trunk(packed)
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    public = [{k: r[k] for k in ("id", "question", "options")} for r in rows]
    batches = list(st.blocks(lm, tok, public, 12))
    expected = {
        rows[j]["id"]: [r["id"] for r in rows[j : j + 4]]
        for j in range(0, len(rows), 4)
    }
    bounds = [layout.markers(b, expected) for b in batches]
    masks = [
        regions(pt[:, 1], b["last"].cpu(), b["x"].shape[1])
        for pt, b in zip(bounds, batches, strict=True)
    ]
    joint = []
    for b in batches:
        x = b["x"].repeat((7, 1))
        kw = st.prepare(lm, x)[1]
        joint.append({"x": x, "kw": kw})
    state = st.batch_state(batches, ["base"])
    scores = {k: {} for k in plan.ARMS}
    families = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, idx, i)
        if 20 <= i <= 27:
            families.append(layer.layer_type)
            for j, b in enumerate(joint):
                intervene(layer, b, state, j, masks[j].cuda())
                stitch(state, j, masks[j])
        else:
            for k in state:
                st.iterate(lm, head, layer, i, batches, state, k, None, scores)
        if i == 19:
            swapped = [
                layout.exchange(h, pt, b["last"].cpu(), "question")
                for h, pt, b in zip(state["base"], bounds, batches, strict=True)
            ]
            for k in plan.ARMS[1:-1]:
                state[k] = list(state["base"] if k == "send" else swapped)
        if i == 27:
            state["restore"] = [stitch(state, j, m) for j, m in enumerate(masks)]
            print("boundary verified", families, flush=True)
        st.release(layer)
        st.progress(i, start)
    st.check_result(scores, rows)
    check(scores["restore"] == scores["question"], "replay mismatch")
    full.dump(
        path,
        {
            "rules": lab_plan.digest(rules),
            "rows": lab_plan.digest(rows),
            "scores": scores,
            "families": families,
            "batched_branches": 7,
            "seconds": time.monotonic() - start,
            "peak": torch.cuda.max_memory_allocated(),
        },
    )
    print("verified", group, len(rows), len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("out", "packed", "source"):
        parser.add_argument(k, type=Path)
    parser.add_argument("group", choices=plan.layout.GROUPS)
    run(**vars(parser.parse_args()))
