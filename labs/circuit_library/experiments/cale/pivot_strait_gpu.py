"""Replay raw token groups before K normalization and isolate one post-gate head."""

from functools import partial

import torch

from experiments.cale import pivot_fjord_attention as attn
from experiments.cale import pivot_fjord_gpu as shared
from experiments.cale import pivot_strait as p
from experiments.cale import pivot_strait_verify as verify
from experiments.cale.causal_stats import check

base = attn.base


def splice(x, y, site, design=p):
    p = design
    check(x.shape == y.shape and x.shape[1] == 64, "token layout")
    if site == "none":
        return x
    if site == "all":
        return y
    ix = torch.tensor(p.SITES[site], device=x.device)
    return x.index_copy(1, ix, y.index_select(1, ix))


def gate(q):
    return q.unflatten(1, (16, 2, 256))[:, :, 1].flatten(1)


def force_open(q):
    result = q.clone()
    result.unflatten(1, (16, 2, 256))[:, :, 1].fill_(64)
    check(torch.sigmoid(gate(result)).eq(1).all(), "unit gate")
    return result


def observe(att, src, other, design=p):
    """Read pre-sigmoid-product vectors by setting the final multiplicative gate to 1."""
    p = design
    q = [attn.query_mix(src["q"], other["q"], bit) for bit in range(4)]
    forced = {i: force_open(q[i]) for i in (0, 1)}
    origin = dict(src, off=forced)
    # Only one K and V slice is live at a time. G cannot change this upstream result.
    records = {}
    for k, v in p.PAIRS:
        donor = {
            "q": other["q"],
            "k": splice(src["k"], other["k"], k, p),
            "v": splice(src["v"], other["v"], v, p),
        }
        for query in (0, 1):
            before = attn.replay(att, origin, donor, 12, off=query)
            for g in (0, 1) if k in p.BINARY and v in p.BINARY else (0,):
                bit = query + 2 * g
                after = attn.replay(att, src, donor, 12 + bit)
                check(
                    (before * gate(q[bit]).sigmoid()).equal(after),
                    "gate reconstruction",
                )
                records[query, g, k, v] = (before, after)
    check(set(records) == set(p.CORNERS), "interventions")
    return records


def outputs(att, records, original, paired, labels, design=p):
    p = design
    check(
        records[0, 0, "none", "none"][1].equal(original)
        and records[1, 1, "all", "all"][1].equal(paired),
        "natural corners",
    )
    w = att.o_proj.weight
    local = {}
    projected = {"native": original}
    for h in p.HEADS:
        cols = base.columns([h]).to(w.device)
        # A fixed head-specific linear diagnostic, without downstream normalization.
        axis = labels.double() @ w.index_select(1, cols).double()
        values = []
        for corner in p.CORNERS:
            before, after = records[corner]
            values.append(
                torch.stack([z.index_select(1, cols) for z in (before, after)])
            )
            name = p.arm(h, *corner)
            if name != "native":
                projected[name] = base.exchange(original, after, cols)
        local[str(h)] = (torch.stack(values, 1).double() * axis).sum(-1).tolist()
    check(tuple(projected) == p.NAMES, "arm order")
    # Preserve the exact 4096-row BF16 projection shape for every call.
    inputs = list(projected.values())
    values = []
    for start in range(0, len(inputs), 64):
        values.extend(base.project(w, *inputs[start : start + 64]).unbind())
    return dict(zip(projected, values, strict=True)), local


def prepare(data, values, design=p):
    p = design
    check(
        tuple(values) == p.NAMES and values["native"].equal(data["value"].cuda()),
        "native write",
    )
    x = data["x"][:, -1].cuda()
    gain = data["gain"].cuda()
    return {k: x + base.pre.old.product(y, gain) for k, y in values.items()}, {}


def readout_axis(t, job, head, design=p):
    p = design
    labels = shared.endpoint(t, job, head.weight.device, p)
    return head.weight[labels[:, 0]].double() - head.weight[labels[:, 1]].double()


def replay_pair(layer, pair, operators, head, job, *, design=p, inspect_pair=None):
    p = design
    check(pair[0]["n"] % 2 == 0 and pair[1]["n"] == pair[0]["n"] + 1, "question order")
    a, b = [t["b"][0]["x"] for t in pair]
    check((a[:, 23] != b[:, 23]).all() and (a != b).sum() == 64, "only cue changes")
    snapshots = [attn.snapshot(layer, t, operators) for t in pair]
    details = {} if inspect_pair is None else inspect_pair(pair, snapshots)
    heads = [t["input"]["heads"].cuda() for t in pair]
    for j, t in enumerate(pair):
        src = snapshots[j]
        att = layer.self_attn
        contrast = readout_axis(t, job, head, p)
        records = observe(att, src, snapshots[1 - j], p)
        values, local = outputs(att, records, heads[j], heads[1 - j], contrast, p)
        del records
        check(
            attn.replay(att, src, snapshots[1 - j], 0).equal(heads[j]),
            "attention restoration",
        )
        shared.bridge.layer35(layer, t, values, prepare=partial(prepare, design=p))
        t["out"].update(local=local, verified=len(p.CORNERS), **details)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    shared.run(
        **vars(shared.port.cli.cli().parse_args()),
        design=p,
        inputs=verify.INPUTS,
        tokens=verify.TOKENS,
        replay_pair=replay_pair,
    )
