"""Read effective attention weights with an identity-valued V and validate native undo."""

import numpy as np
import torch

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_littoral as p
from experiments.cale import pivot_littoral_basis as basis
from experiments.cale import pivot_littoral_verify as verify
from experiments.cale import pivot_strait_gpu as prior
from experiments.cale.causal_stats import check

attn, engine = prior.attn, prior.shared
pre, port, st = engine.pre, engine.port, engine.st


def identity(x):
    check(x.ndim == 3 and x.shape[1:] == (64, 512), "V shape")
    eye = torch.eye(64, dtype=x.dtype, device=x.device)
    pattern = torch.cat([eye, eye.roll(17, 1), eye * 0, eye * 0], 1)
    return pattern.repeat(1, 2)[None].expand_as(x).contiguous()


def decode(block):
    check(
        block.shape[-1] == 256
        and block[..., 64:128].equal(block[..., :64].roll(17, -1))
        and not block[..., 128:].count_nonzero().item(),
        "permuted basis",
    )
    return block[..., :64].float()


def slice_heads(x):
    return x.unflatten(-1, (16, 256))[:, list(p.HEADS)]


def one_or_complement(a, b, j, back):
    src, donor = (b, a) if back else (a, b)
    result = src.clone()
    result[:, j] = donor[:, j]
    return result


def single_effects(read, x, y):
    # At fixed gate let D(k,v)=f(Q0,k,v)-f(Q1,k,v). Four D values give J.
    base = {}
    anchors = []
    for k in (0, 1):
        for v in (0, 1):
            z = read((x, y)[k]["k"], (x, y)[v]["v"])
            anchors.extend(z)
            base[k, v] = z[0] - z[1]
    whole = base[1, 1] - base[1, 0] - base[0, 1] + base[0, 0]

    def cost(k, v):
        a, b = read(k, v)
        return a - b

    scores = []
    for j in basis.POSITIONS:
        row = []
        for back in (False, True):
            k, v = [one_or_complement(x[s], y[s], j, back) for s in ("k", "v")]
            empty_k = cost(x["k"], v)
            empty_v = cost(k, x["v"])
            key = cost(k, y["v"]) - empty_v - base[0, 1] + base[0, 0]
            value = cost(y["k"], v) - base[1, 0] - empty_k + base[0, 0]
            joint = cost(k, v) - empty_v - empty_k + base[0, 0]
            effects = torch.stack([key, value, joint], -1)
            row.append(whole[..., None] - effects if back else effects)
        scores.append(torch.stack(row, -1))
    return torch.stack(anchors, -1), torch.stack(scores, -1)


def measure(att, src, other, axis):
    forced = {
        q: prior.force_open(attn.query_mix(src["q"], other["q"], q)) for q in (0, 1)
    }
    origin = dict(src, off=forced)
    gate = slice_heads(prior.gate(src["q"]).sigmoid())
    # Linear diagnostic uses the same recipient axis in every corner.
    delta_v = other["v"][:, :, :256].double() - src["v"][:, :, :256].double()
    effective = torch.stack([axis, axis * gate.double()], dim=2)
    values = torch.einsum("bid,bhsd->bhsi", delta_v, effective)

    def replay(k, v):
        donor = {"q": other["q"], "k": k, "v": v}
        return [slice_heads(attn.replay(att, origin, donor, 12, off=q)) for q in (0, 1)]

    marker = identity(src["v"])
    probs = []
    for key in basis.KEYS:
        k = prior.splice(src["k"], other["k"], key, p)
        read = replay(k, marker)
        probs.append(decode(torch.stack(read, dim=-2)))
    weights = torch.stack(probs, dim=2)
    check(
        (weights >= 0).all() and (weights.sum(-1) - 1).abs().max() <= 0.005,
        "basis mass",
    )

    def score(k, v):
        return [
            (torch.stack([z, z * gate], dim=2).double() * axis[:, :, None, :]).sum(-1)
            for z in replay(k, v)
        ]

    anchor, edits = single_effects(score, src, other)
    return {"probability": weights, "value": values, "anchor": anchor, "single": edits}


def bind_anchor(anchors, row):
    for i, h in enumerate(p.HEADS):
        indices = [
            p.CORNERS.index((q, 0, k, v))
            for k in p.BINARY
            for v in p.BINARY
            for q in (0, 1)
        ]
        expected = np.asarray(row["local"][str(h)])[:, indices, :].transpose(2, 0, 1)
        check(np.array_equal(anchors[:, i], expected), "anchor")


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"probe-{job}.npz"
    check(not path.exists() and dest.name == "pivot-658", "fresh measurement")
    prefix = dest / f"prefix-{job}.json"
    trace = dest / f"trace-{job}.json"
    start, observed = map(preflight.read, (prefix, trace))
    check(
        start["spec"]
        == p.spec()
        == observed["spec"]
        == preflight.read(p.ROOT / verify.INPUTS)
        and start["tokens"] == verify.TOKENS[job]
        and start["job"] == job == observed["job"]
        and pre.sha(prefix) == observed["prefix"],
        "inputs",
    )
    lm, head, tok = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(pre.sha(idx) == p.spec()["index"] and head.bias is None, "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    layer = lm.layers[35]
    check(
        pre.projection(layer, source, index)
        == start["projection"]
        == observed["projection"]
        and engine.capture.check_weights(layer, source, index)
        == start["factors"]
        == observed["factors"],
        "same rows",
    )
    rows = folder / f"rows-{job}.safetensors"
    check(rows.is_file(), "query rows")
    operators, packs = attn.pack(layer.self_attn.q_proj.weight, rows)
    check(packs == observed["packs"], "query rows")
    prompts = p.encode(tok, job)
    check(lab_plan.digest(prompts) == start["tokens"], "prompt identity")
    layer.mlp.experts = port.grid.Grid(st.raw_experts(source, index, 35))
    result = []
    att = layer.self_attn
    for n in range(0, p.CELLS, 2):
        pair = []
        for i in (n, n + 1):
            batch = port.base.batch(lm, prompts[i])
            batch.pop("initial")
            pair.append(
                {
                    "b": (batch,),
                    "input": pre.restore(folder, job, i, start["rows"][i]),
                    "n": i,
                }
            )
        snapshots = [attn.snapshot(layer, t, operators) for t in pair]
        for j, t in enumerate(pair):
            x, y = snapshots[j], snapshots[1 - j]
            labels = prior.readout_axis(t, job, head, p)
            axis = torch.stack(
                [
                    labels
                    @ att.o_proj.weight.index_select(
                        1, prior.base.columns([h]).to(labels.device)
                    ).double()
                    for h in p.HEADS
                ],
                dim=1,
            )
            values = measure(att, x, y, axis)
            arrays = {k: tensor.cpu().numpy() for k, tensor in values.items()}
            bind_anchor(arrays["anchor"], observed["rows"][n + j])
            check(
                attn.replay(att, x, y, 0).cpu().equal(t["input"]["heads"])
                and attn.replay(att, x, y, 15)
                .cpu()
                .equal(pair[1 - j]["input"]["heads"]),
                "restored native corners",
            )
            result.append(arrays)
        print("verified", job, n + 2, flush=True)
    st.release(layer)
    check(
        len(result) == p.CELLS and pre.sha(prefix) == observed["prefix"], "completeness"
    )
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            job=job,
            trace=pre.sha(trace),
            plan=lab_plan.digest(basis.PLAN),
            **{k: np.stack([r[k] for r in result]) for k in result[0]},
        )
    print(pre.sha(path), path, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
