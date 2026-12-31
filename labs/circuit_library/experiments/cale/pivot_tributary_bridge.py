"""Temporary last-position column ablations, packaged restores and live layer 35 replay."""

import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import linear

from experiments.cale import pivot_chicory_bridge as br
from experiments.cale import pivot_crossflow_bridge as cross
from experiments.cale import pivot_tributary as p
from experiments.cale import pivot_tributary_prefix as pre
from experiments.cale.causal_stats import check

st, prev = br.st, br.prev


def groups(order):
    check(sorted(order) == list(range(16)), "head permutation")
    for k in p.SIZES:
        for peer, ids in (("", order[:k]), ("Peer", order[k : 2 * k])):
            yield k, peer, ids


def columns(ids):
    check(
        ids and len(set(ids)) == len(ids) and min(ids) >= 0 and max(ids) < 16,
        "head indices",
    )
    return torch.tensor(
        [k * 256 + j for k in ids for j in range(256)], dtype=torch.long
    )


def pack(w, order, path):
    check(w.shape == (2048, 4096) and w.dtype == torch.bfloat16, "projection layout")
    payload = {}
    for k, peer, ids in groups(order):
        key = str(k) + peer
        cols = columns(ids)
        payload[key] = w.index_select(1, cols.to(w.device)).contiguous().cpu()
        payload[key + "Cols"] = cols
    if not path.exists():
        save_file(payload, str(path))
    saved = load_file(str(path))
    check(
        set(saved) == set(payload)
        and all(
            saved[t].dtype == v.dtype and saved[t].equal(v) for t, v in payload.items()
        ),
        "column pack",
    )
    operators = {}
    for k, peer, _ in groups(order):
        key = str(k) + peer
        cols = saved[key + "Cols"].to(w.device)
        mask = w.index_fill(1, cols, 0)
        recovered = mask.index_copy(1, cols, saved[key].to(w.device))
        check(
            not mask.index_select(1, cols).any() and recovered.equal(w),
            "restore weights",
        )
        operators[key] = (cols, mask, recovered)
    return operators, {key: pre.digest(t) for key, t in saved.items()}


def exchange(x, donor, cols):
    return x.index_copy(1, cols, donor.index_select(1, cols))


def project(w, *inputs):
    # Keep the same 4096-row BF16 GEMM shape as the batched prefill.
    check(
        0 < len(inputs) <= 64 and all(x.shape == (64, 4096) for x in inputs),
        "projection inputs",
    )
    full = w.new_zeros(64, 64, 4096)
    full[: len(inputs)] = torch.stack(inputs)
    return linear(full, w)[: len(inputs)].clone()


def projections(w, operators, x, y):
    base, whole = project(w, x, y)
    values = {"native": base, "whole": whole}
    for n in p.SIZES:
        for suffix in ("", "Peer"):
            cols, mask, recovered = operators[str(n) + suffix]
            put, omit = exchange(x, y, cols), exchange(y, x, cols)
            check(
                exchange(put, x, cols).equal(x) and exchange(omit, y, cols).equal(y),
                "undo head input",
            )
            zero = x.index_fill(1, cols, 0)
            a, b, z = project(w, put, omit, zero)
            off, cancel, opposite, control = project(mask, x, put, y, omit)
            check(
                off.equal(cancel) and off.equal(z) and opposite.equal(control),
                "column cut",
            )
            replay = project(recovered, x, y, put, omit)
            check(torch.stack([base, whole, a, b]).equal(replay), "restored outputs")
            for action, t in zip(p.ACTIONS, (a, b, off), strict=True):
                values[f"{n}{action}{suffix}"] = t
    return values


def controls(origin, treated):
    moves = cross.motions(treated.double() - origin.double())
    ordered = moves[[0, 3, 4, 1, 2]]
    points = br.match(origin.double(), ordered, origin.dtype)
    check(points[0].equal(treated), "actual displacement")
    v = (points.double() - origin.double()).transpose(0, 1)
    gram = v @ v.transpose(-1, -2)
    return points[1:], [gram[z::2].sum(0).tolist() for z in (0, 1)]


def writes(d, values):
    check(values["native"].equal(d["value"].cuda()), "projection replay")
    x = d["x"][:, -1].cuda()
    gain = d["gain"].cuda()
    starts = {name: x + pre.old.product(v, gain) for name, v in values.items()}
    geometry = {}
    for size in p.SIZES:
        for action in p.ACTIONS:
            key = f"{size}{action}"
            data, geometry[key] = controls(starts[p.BASES[action]], starts[key])
            for suffix, v in zip(p.ROT, data, strict=True):
                starts[key + suffix] = v
    check(set(starts) == set(p.NAMES), "interventions")
    return starts, geometry


def replay(layer, t, peer, operators):
    d = t.pop("input")
    i = t["n"]
    b, rb = t["b"]
    check(
        (i ^ 1) == peer["n"]
        and b["x"][:, 40:56:3].equal(peer["b"][0]["x"][:, 40:56:3]),
        "same letters",
    )
    w = layer.self_attn.o_proj.weight
    x = d["x"].cuda()
    h = d["heads"].cuda()
    swap = peer["heads"].cuda()
    values = projections(w, operators, h, swap)
    check(values["whole"].equal(peer["value"].cuda()), "opposite value")
    starts, geometry = writes(d, values)
    fixed = {k: (v + d["mlp"].cuda()).cpu() for k, v in starts.items()}
    check(fixed["native"].equal(d["y"]), "native MLP")
    perm = st.forward(layer, rb, x.roll(17, 0))
    captured = []

    def take(_, args, out):
        captured.append((prev.last(args[0]), prev.last(out)))

    with br.reuse(layer):
        with layer.self_attn.o_proj.register_forward_hook(take):
            native, r = br.take(layer, b, x, False)
        check(
            len(captured) == 1
            and captured[0][0].equal(h)
            and captured[0][1].equal(values["native"])
            and r["before"].equal(starts["native"])
            and native[:, -1].cpu().equal(d["y"])
            and native.roll(17, 0).equal(perm),
            "native layer 35",
        )
        live = {"native": native[:, -1].cpu()}
        # Only the last input to the MLP changes. All compared projected writes
        # use the exact checkpoint factor and the original four gains.
        for name in (*p.NAMES[1:], "native"):
            seen = []

            def apply(_, args, name=name):
                check(args[0][:, -1].equal(starts["native"]), "recipient residual")
                return (prev.old.replace_last(args[0], starts[name]), *args[1:])

            def verify(_, args, out, seen=seen):
                seen.append(out[1][:, -1].clone())

            op = layer.mlp_hyper_connection
            with op.register_forward_pre_hook(apply), op.register_forward_hook(verify):
                y = st.forward(layer, b, x)
            check(
                len(seen) == 1
                and seen[0].equal(starts[name])
                and y[:, :-1].equal(native[:, :-1]),
                "residual replay",
            )
            if name == "native":
                check(y.equal(native), "restored layer 35")
            live[name] = y[:, -1].cpu()
        check(st.forward(layer, b, x).equal(native), "unhooked layer 35")
    t["y"] = native.cpu()
    t["last"] = {"live": live, "fixed": fixed}
    t["out"] = {
        "geometry": geometry,
        "alignment": pre.attribution(w, h, swap),
        "checked": len(starts),
    }
