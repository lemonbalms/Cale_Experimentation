"""Replay the last MoE with original attention, physical layout and native anchors."""

import json
import time

import torch
from safetensors.torch import load_file

from experiments.cale import binding_plan as p
from experiments.cale import binding_seal as seal
from experiments.cale import causal_glyph_gpu as g
from experiments.cale import detached_readout as dr
from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def shuffles(x):
    # Sort each sign-normalized background by an independent random order
    # before grouping by magnitude. A within-group one-step cycle is bijective
    # and has no fixed points except for singletons.
    out = []
    for seed in p.RULES["control_seeds"]:
        gen = torch.Generator(device=x.device).manual_seed(seed)
        noise = torch.rand(x.shape, generator=gen, device=x.device)
        order = noise.argsort(dim=-1)
        mag = x.float().abs().gather(-1, order)
        values, rank = mag.sort(dim=-1, stable=True)
        idx = order.gather(-1, rank)
        pos = torch.arange(x.shape[-1], device=x.device).expand_as(idx)
        first = (
            torch.where((pos == 0) | (values != values.roll(1, -1)), pos, 0)
            .cummax(-1)
            .values
        )
        nxt = torch.where(
            (pos == x.shape[-1] - 1) | (values != values.roll(-1, -1)), first, pos + 1
        )
        perm = torch.empty_like(idx).scatter_(-1, idx, idx.gather(-1, nxt))
        check(
            torch.equal(perm.sort(dim=-1).values, pos)
            and torch.equal(x.abs(), x.abs().gather(-1, perm)),
            "invalid control",
        )
        out.append(perm)
    return out


def compose(layer, x):
    inp, orig, gain = layer.mlp_hyper_connection(x)
    z = layer.mlp(inp)
    return (
        orig[:, -1:]
        + (z[:, -1:].unsqueeze(-2) * gain[:, -1:].unsqueeze(-1)).flatten(-2)
    )[:, 0]


def edits(r, a, donor, spaces, perms):
    x = r + a
    parts, info = g.pieces(r, donor, spaces)
    check(
        torch.equal((r.double() + parts["join"]).bfloat16(), donor), "R reconstruction"
    )
    out = {}
    for k in p.PARTS:
        d = parts["carry" if k == "full" else k]
        y = (r.double() + d).bfloat16() + a
        actual = y.double() - x.double()
        length = g.axis.length(d)
        realized = g.axis.length(actual)
        out[k] = y
        controls = g.axis.rotated_arms(x, y, perms)
        info[k] = {
            "length": length.tolist(),
            "actual": realized.tolist(),
            "cos": (
                g.axis.dot(d, actual) / (length * realized).clamp_min(1e-30)
            ).tolist(),
        }
        for j, (value, stat) in enumerate(controls):
            name = f"null{j}"
            out[k + "_" + name] = value
            info[k][name] = stat
    out["join"] = (r.double() + parts["join"]).bfloat16() + a
    check(
        torch.equal(out["full"], out["join"]) and torch.equal(out["full"], donor + a),
        "join",
    )
    return out, info


def snapshots(out, shard, seed):
    data = preflight.read(out / f"part-{shard}.json")
    states = load_file(out / f"states-{shard}.safetensors")
    check(
        data["conditions"] == seal.SIGNED[seed]
        and {k: dr.digest(t) for k, t in states.items()} == data["states"],
        "state digest",
    )
    rows = p.generate(seed)
    ids = {r["id"]: i for i, r in enumerate(rows)}
    order = [[ids[s] for s in group] for group in data["ids"]]
    check(
        sorted(i for group in order for i in group)
        == [i for i in range(len(rows)) if i // 32 % 3 == int(shard)],
        "indices",
    )
    positions = {
        i: states[f"R{j}"][k] for j, row in enumerate(order) for k, i in enumerate(row)
    }
    return data, states, order, positions


@torch.inference_mode()
def run(out, packed, source, shard):
    seed = seal.verify(out)
    path = out / f"swap-{shard}.json"
    check(not path.exists(), "already done")
    data, states, order, positions = snapshots(out, shard, seed)
    lm, head, tok = st.load_trunk(packed)
    weights, info = p.g.weights(source, packed, tok)
    check(info == p.g.HEAD and torch.equal(head.cpu(), weights[:4]), "readout changed")
    decoder = dr.Readout(out.parent / "qwen4-letter-decoder", "cuda")
    spaces = [g.basis(w).cuda() for w in weights.chunk(2)]
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    layer = lm.layers[39]
    layer.mlp.experts = st.raw_experts(source, index, 39)
    t = time.monotonic()
    log = []
    for j, indices in enumerate(order):
        x, a, r, h = [states[k + str(j)].cuda() for k in "XARH"]
        check(torch.equal(x[:, -1:], r + a), "entry")
        perm = shuffles(x[:, -1:])
        saved = x.clone()

        def replay(x=x, h=h, j=j):
            z = compose(layer, x)
            check(torch.equal(z, h), "MLP replay")
            v = decoder(z).tolist()
            check(v == data["logits"][-1][j][-1], "logit replay")
            return v

        group = {"native": replay()}
        for name, mask in p.MASKS.items():
            donor = torch.stack([positions[i ^ mask] for i in indices]).cuda()
            interventions, stats = edits(r, a, donor, spaces, perm)
            preds = {}
            for k, y in interventions.items():
                x[:, -1:].copy_(y)
                z = compose(layer, x)
                if k == "full":
                    full_state = z.clone()
                if k == "join":
                    check(torch.equal(full_state, z), "join after MLP")
                preds[k] = decoder(z).tolist()
            check(preds["full"] == preds["join"], "logit join")
            x[:, -1:].copy_(r + a)
            check(torch.equal(x, saved), "untouched context")
            group[name] = {"scores": preds, "stats": stats, "restore": replay()}
        log.append(group)
        if (j + 1) % 8 == 0:
            st.progress(4, t)
            print("complete batches", j + 1, flush=True)
    st.release(layer)
    record = {
        "parent": lab_plan.digest(data),
        "conditions": seal.SIGNED[seed],
        "ids": data["ids"],
        "groups": log,
    }
    full.atomic(path, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print("verified", out.name, shard, len(log) * 8, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run(**g.axis.base.line.gpu.link.parser())
