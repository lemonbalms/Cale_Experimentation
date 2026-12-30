"""Re-execute all cells and resolve the selected site on independent pairs."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_cube_gpu as cube
from experiments.cale import pivot_fold_gpu as fold
from experiments.cale import pivot_twin as p
from experiments.cale.causal_stats import check

g = cube.g


def split(a, b):
    def parts(x):
        y = x.double().reshape(len(x) // 2, 2, -1)
        mean = y.mean(1, keepdim=True)
        delta = y - mean
        check((delta + mean).to(x.dtype).reshape_as(x).equal(x), "recombine")
        return mean, delta, delta.norm(dim=2, keepdim=True)

    c, x, n = parts(a)
    d, y, m = parts(b)
    nonzero = (n > 0) & (m > 0)
    length = torch.where(nonzero, x * (m / n.clamp_min(1e-80)), x)
    direction = torch.where(nonzero, y * (n / m.clamp_min(1e-80)), x)
    check(
        torch.allclose(
            length.norm(dim=2, keepdim=True),
            torch.where(nonzero, m, n),
            atol=1e-8,
            rtol=1e-8,
        )
        and torch.allclose(
            direction.norm(dim=2, keepdim=True), n, atol=1e-8, rtol=1e-8
        ),
        "length",
    )
    cosine = (x * y).sum(-1, keepdim=True) / (n * m).clamp_min(1e-80)
    edits = {
        k: z.to(a.dtype).reshape_as(a)
        for k, z in (
            ("center", d + x),
            ("difference", c + y),
            ("length", c + length),
            ("direction", c + direction),
        )
    }
    rotated, geo = cube.head_controls(a, b)
    edits.update(positive=rotated["plus"], negative=rotated["minus"])
    geometry = torch.stack(
        [
            n.flatten(),
            m.flatten(),
            cosine.flatten(),
            *((z.double() - a.double()).norm(dim=1) for z in edits.values()),
        ],
        1,
    )
    return edits, geo, geometry


def extra(layer, t, peer, host):
    selected = [5]

    def flatten(x):
        return x["heads"][:, selected].flatten(1)

    base, other = flatten(t), flatten(peer)
    changes, stats, geometry = split(base, other)
    t["record"].update(control=stats.tolist(), split=geometry.tolist())
    grid = layer.mlp.experts
    layer.mlp.experts = cube.prior.ReusePrefix(grid)

    def run(x, mode):
        def head(_, args):
            out = args[0].clone().reshape(64, 64, 32, 128)
            check(out[:, -1].equal(t["heads"]), "before manipulation")
            state = out[:, -1]
            state[:, selected] = x.reshape(64, len(selected), 128)
            if mode == "swap":
                state[:, 5] = state[:, 5].reshape(32, 2, 128).flip(1).flatten(0, 1)
            return (out.reshape_as(args[0]),)

        with layer.linear_attn.out_proj.register_forward_pre_hook(head):
            return g.st.forward(layer, t["b"][0], t["initial"])

    try:
        undo = other.clone()
        undo.copy_(base)
        for label, x in {
            "native": base,
            "whole": other,
            **changes,
            "undo": undo,
        }.items():
            for mode in p.prev.MODES:
                y = run(x, mode)
                check(
                    y[:, :-1].cpu().equal(t["states"]["clean"][:, :-1]), "same prefix"
                )
                item = y[:, -1].cpu()
                if label in ("native", "whole", "undo"):
                    mask = (63 * host) ^ (p.BIT if label == "whole" else 0)
                    check(
                        item.equal(t["tails"][p.prev.score_key(mask, mode)]),
                        "full transfer and restoration",
                    )
                else:
                    t["tails"][label + "." + mode] = item
    finally:
        layer.mlp.experts = grid


def run(dest, packed, source, folder, job):
    path = dest / f"twin-{job}.json"
    ref = p.ROOT / "pivot-cube.json"
    check(
        dest.name == "pivot-402"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-twin-inputs.json") == p.spec()
        and g.port.capture.file_hash(ref) == p.PRIOR
        and preflight.read(ref)["selection"]["site"] == p.SITE,
        "reference",
    )
    slots = []
    counters = [[0, 0, 0] for i in range(38)]

    def encode(tok):
        seq, positions = cube.prior.prev.prompts(tok, job, p.pairs())
        check(positions == [21, 27, 23], "tokens")
        for i, rows in enumerate(seq):
            check(
                all(
                    [q for q, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
                    == [27]
                    for a, b in zip(rows, seq[p.prev.prev.partner(i)], strict=True)
                ),
                "reply only",
            )
        return seq

    def verify(layer):
        check(
            layer.ple is None
            and g.edit.digest(layer.attn_hyper_connection.block_inject_weight.weight)
            == p.prev.INJECTION
            and g.edit.digest(layer.linear_attn.out_proj.weight) == p.prev.OUTPUT,
            "parameter",
        )

    def step(layer, lm, head, i, t):
        if i < 38:
            fold.step(g, layer, lm, head, i, t, counters)
        elif i == 38:
            if not slots:
                verify(layer)
            cube.prepare(layer, t)
            t["initial"] = t["states"]["clean"]
            slots.append(t)
            if len(slots) == 16:
                for j, entry in enumerate(slots):
                    peer = slots[p.prev.prev.partner(j)]
                    a, b = entry["b"][0], peer["b"][0]
                    check(
                        a["last"].equal(b["last"])
                        and all(
                            cube.positions_equal(a["kw"].get(k), b["kw"].get(k))
                            for k in (
                                "position_ids",
                                "position_embeddings",
                                "cache_position",
                            )
                        ),
                        "positions",
                    )
                    cube.early(layer, entry, peer)
                for j, entry in enumerate(slots):
                    peer = slots[p.prev.prev.partner(j)]
                    host = (j // 2) % 2
                    cube.assemble(entry, peer, host)
                    extra(layer, entry, peer, host)
                verify(layer)
                for entry in slots:
                    for name in ("bank", "heads", "z", "initial"):
                        del entry[name]
                slots.clear()
        else:
            check(layer.ple is None, "no extra input")
            cube.late(layer, lm, head, t)

    out = g.port.compute(packed, source, job, step, prompts=encode)
    check(out["weights"]["source38"] == p.prev.OUTPUT, "matrix")
    out.update(
        spec=p.spec(),
        prior=p.PRIOR,
        parameter=p.prev.INJECTION,
        positions=[21, 27, 23],
        selected=p.SITE,
        fold=counters,
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
