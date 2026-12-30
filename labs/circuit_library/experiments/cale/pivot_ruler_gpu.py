"""Causal curve for the paired head signal with live downstream layers."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_cube_gpu as cube
from experiments.cale import pivot_fold_gpu as fold
from experiments.cale import pivot_ruler as p
from experiments.cale.causal_stats import check

g = cube.g


def parts(a):
    x = a.double().unflatten(0, (-1, 2))
    c = x.mean(1)
    d = x[:, 0] - c
    check((c - d).to(a.dtype).equal(x[:, 1].to(a.dtype)), "pair inversion")
    return c, d, d.norm(dim=1, keepdim=True)


def ratio(n, m):
    return torch.where(n > 0, m / n.clamp_min(1e-80), 1.0)


def interventions(a, b, u, v, host):
    c, d, n = parts(a)
    _, y, m = parts(b)
    ratio_same = ratio(n, m)
    ratio_ac = ratio(parts(u)[2], parts(v)[2])
    pairs = d.reshape(len(d), -1, 2)
    r = torch.stack((pairs[:, :, 1], -pairs[:, :, 0]), -1).flatten(1) / 2
    check(
        torch.allclose((d * r).sum(1), torch.zeros_like(n[:, 0]), atol=1e-10)
        and torch.allclose(r.norm(dim=1, keepdim=True), n / 2),
        "rotation",
    )
    vectors = {k: w * d for k, w in p.SWEEP.items()}
    vectors.update(
        plus=d + r,
        minus=d - r,
        length=d * ratio_same,
        direction=torch.where((n > 0) & (m > 0), y * ratio(m, n), d),
        both=y,
        clip=d * ratio_same.clamp(0.5, 1.5),
        foreign=d * ratio_ac.clamp(0.5, 1.5),
        fixed=d * (0.7 if host == 0 else 1 / 0.7),
    )
    outputs = {
        k: torch.stack((c + x, c - x), 1).flatten(0, 1).to(a.dtype)
        for k, x in vectors.items()
    }
    outputs["whole"] = b
    check(
        set(outputs) == set(p.ARMS) and outputs["native"].equal(a),
        "restoring original inputs",
    )
    stats = {}
    for k, x in outputs.items():
        delta = (x.double() - a.double()).unflatten(0, (-1, 2))
        size = delta.flatten(1).norm(dim=1)
        stats[k] = torch.stack(
            (parts(x)[2][:, 0], size, ((delta[:, 0] - delta[:, 1]) * d).sum(1)), 1
        ).tolist()
    return outputs, stats


def encode(tok, job, rows, groups=3):
    batch = [
        p.phrase.encode(tok, words, frame)
        for words, frame in p.layout(rows, job, groups)
    ]
    for i, seq in enumerate(batch):
        for mask, idx in ((4, 21), (2, 27), (1, 23)):
            check(
                all(
                    [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
                    == [idx]
                    for a, b in zip(seq, batch[i ^ mask], strict=True)
                ),
                "single-token factor",
            )
        check(
            all(
                [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y] == [55]
                for a, b in zip(seq[::2], seq[1::2], strict=True)
            ),
            "ending only",
        )
    return batch


def verify(layer):
    check(
        layer.ple is None
        and g.edit.digest(layer.attn_hyper_connection.block_inject_weight.weight)
        == p.prev.prev.INJECTION
        and g.edit.digest(layer.linear_attn.out_proj.weight) == p.prev.prev.OUTPUT,
        "parameters",
    )


def apply(layer, t, edits, record):
    grid = layer.mlp.experts
    layer.mlp.experts = cube.prior.ReusePrefix(grid)
    tails = {}
    clean = None

    def run(x, swap):
        def hook(_, args):
            z = args[0].clone().reshape(64, 64, 32, 128)
            check(z[:, -1].equal(t["heads"]), "native read")
            z[:, -1, 5] = x if not swap else x.reshape(32, 2, 128).flip(1).flatten(0, 1)
            return (z.reshape_as(args[0]),)

        with layer.linear_attn.out_proj.register_forward_pre_hook(hook):
            return g.st.forward(layer, t["b"][0], t["states"]["clean"])

    try:
        for label, x in edits.items():
            for mode in p.MODES:
                y = run(x, mode == "swap")
                if clean is None:
                    check(
                        label == "native"
                        and mode == "clean"
                        and y.roll(17, 0).cpu().equal(t["roll"]),
                        "native 38",
                    )
                    clean = y
                check(y[:, :-1].equal(clean[:, :-1]), "prefix 38")
                tails[label + "." + mode] = y[:, -1].cpu()
            if label == "zero":
                check(tails["zero.clean"].equal(tails["zero.swap"]), "zero difference")
        undo = x.clone()
        undo.copy_(t["heads"][:, 5])
        restored = run(undo, False)
        check(restored.equal(clean), "restored head")
        tails["undo.undo"] = restored[:, -1].cpu()
        t.update(record=record, tails=tails, states={"clean": clean.cpu()})
    finally:
        layer.mlp.experts = grid


def early(layer, slots):
    for i, t in enumerate(slots):

        def signal(index):
            return slots[index]["heads"][:, 5]

        a = signal(i)
        rec = {"delta": parts(a)[1].tolist()}
        if i < 16:
            j = 16 + i % 8
            edits, rec["measure"] = interventions(
                a, signal(i ^ 2), signal(j), signal(j ^ 2), (i // 2) % 2
            )
            edits = {key: edits[key] for key in p.ARMS}
        else:
            edits = {"native": a}
        apply(layer, t, edits, rec)


def execute(plan, dest, packed, source, job, key, idx, prior, operate, *, groups=3):
    frames = 8 * groups
    path = dest / f"{key}-{job}.json"
    ref = plan.ROOT / f"pivot-{prior}.json"
    check(
        dest.name == f"pivot-{idx}"
        and not path.exists()
        and preflight.read(plan.ROOT / f"pivot-{key}-inputs.json") == plan.spec()
        and g.port.capture.file_hash(ref) == plan.PRIOR,
        "inputs",
    )
    slots = []
    counters = [[0, 0, 0] for i in range(38)]

    def step(layer, lm, head, i, t):
        if i < 38:
            fold.step(g, layer, lm, head, i, t, counters)
        elif i == 38:
            if not slots:
                verify(layer)
            cube.prepare(layer, t)
            slots.append(t)
            if len(slots) == frames:
                operate(layer, slots)
                verify(layer)
                for entry in slots:
                    for name in ("heads", "z"):
                        del entry[name]
                slots.clear()
        else:
            check(layer.ple is None, "39 inputs")
            cube.prior.late(layer, lm, head, t)

    def prompts(tok):
        # Existing three-panel overrides accept exactly three arguments.
        args = tok, job, plan.pairs()
        return encode(*args) if groups == 3 else encode(*args, groups=groups)

    out = g.port.compute(packed, source, job, step, prompts=prompts)
    check(
        out["weights"]["source38"] == p.prev.prev.OUTPUT and len(out["rows"]) == frames,
        "grid",
    )
    out.update(
        spec=plan.spec(),
        prior=plan.PRIOR,
        parameter=p.prev.prev.INJECTION,
        positions=[21, 27, 23],
        fold=counters,
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


def run(dest, packed, source, folder, job):
    execute(p, dest, packed, source, job, "ruler", 403, "twin", early)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
