"""Swap the bypass while holding every attention input, output and injection gain fixed."""

import torch

from experiments.cale import pivot_arrow_gpu as a
from experiments.cale import pivot_strand as p
from experiments.cale.causal_stats import check

g, base, peer = a.g, a.base, a.peer


def mix(x, mask):
    blocks = x.unflatten(-1, (4, 2048))
    y = peer(blocks)
    return torch.cat(
        [
            v[..., i, :]
            for i, v in enumerate(y if mask & bit else blocks for bit in p.SINGLES)
        ],
        dim=-1,
    )


def rotate(x, y):
    turns = a.lattice.rotate(x.unflatten(-1, (4, 2048)), y.unflatten(-1, (4, 2048)))
    variants = {k: v.flatten(-2) for k, v in turns.items()}
    return variants, a.gram(a.metrics(x, y, *(variants[s] for s in p.SENSES))).tolist()


def edits(x, ids, i):
    y = peer(x)
    arms = {p.NATIVE: x, **{str(m): mix(x, m) for m in range(1, 16)}}
    check(
        arms[p.FULL].equal(y)
        and all(mix(arms[str(m)], m).equal(x) for m in range(1, 16)),
        "involutions",
    )
    means = None
    if p.FRAMES[i % 8] == ("copy", "Reply", "last"):
        left, right = [ord(c) - 33 for c in p.PANELS[i // 8]]
        check(
            bool(
                (
                    ((ids == left) & (peer(ids) == right))
                    | ((ids == right) & (peer(ids) == left))
                ).all()
            ),
            "endpoints",
        )
        means = (x[ids == left].double() - x[ids == right].double()).sum(0).tolist()
    turns = {}
    for k in p.CONTROLS:
        before, after = (
            (y, arms[str(15 ^ int(k[4:]))]) if k.startswith("back") else (x, arms[k])
        )
        variants, turns[k] = rotate(before, after)
        arms.update({k + "." + s: z for s, z in variants.items()})
    return arms, {"turns": turns, "calibration": means}


def early(layer, t, i, plan, build):
    grid = layer.mlp.experts
    layer.mlp.experts = base.cube.prior.ReusePrefix(grid)
    arms, record = {}, {}
    native = None
    background = []
    tails = {}
    try:
        for label in (*plan.ARMS, "undo.undo"):
            seen = []

            def change(_, args, out, label=label, seen=seen):
                nonlocal arms, record
                val = out[1][:, -1]
                check(
                    args[0].equal(out[1])
                    and val.shape == (64, 8192)
                    and out[2][:, -1].equal(2 * (t["z"] / 4).sigmoid()),
                    "fixed residual and gains",
                )
                if not background:
                    background.append(val.clone())
                    arms, record = build(
                        background[0], t["b"][0]["x"][:, 55].to(val.device), i
                    )
                    check(
                        tuple(arms) == plan.ARMS
                        and arms[p.NATIVE].equal(val)
                        and arms[p.FULL].equal(peer(val)),
                        "swap order",
                    )
                check(val.equal(background[0]), "residual unchanged before edit")
                updated = out[1].clone()
                updated[:, -1] = (
                    peer(arms[p.FULL]) if label == "undo.undo" else arms[label]
                )
                seen.append("res")
                return out[0], updated, out[2]

            def fixed(_, args, seen=seen):
                check(
                    args[0].reshape(64, 64, 32, 128)[:, -1].equal(t["heads"]),
                    "fixed attention",
                )
                seen.append("head")

            with (
                layer.attn_hyper_connection.register_forward_hook(change),
                layer.linear_attn.out_proj.register_forward_pre_hook(fixed),
            ):
                y = g.st.forward(layer, t["b"][0], t["states"]["clean"])
            check(seen == ["res", "head"], "hook order")
            if native is None:
                native = y
                check(native.roll(17, 0).cpu().equal(t["roll"]), "permuted native")
            check(y[:, :-1].equal(native[:, :-1]), "prefix fixed")
            if label == "undo.undo":
                check(y.equal(native), "restored residual")
            tails[label] = y[:, -1].cpu()
        t.update(record=record, tails=tails, states={"clean": native.cpu()})
    finally:
        layer.mlp.experts = grid


def run(dest, packed, source, folder, job):
    def operate(layer, slots):
        for i, t in enumerate(slots):
            early(layer, t, i, p, edits)

    base.execute(p, dest, packed, source, job, "strand", 414, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
