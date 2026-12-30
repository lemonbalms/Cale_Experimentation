"""Evaluate the complete layer 38 to layer 39 crossover with live expert routing."""

import json
from contextlib import ExitStack

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_cube as p
from experiments.cale import pivot_fold_gpu as fold
from experiments.cale import pivot_lexeme_gpu as prior
from experiments.cale.causal_stats import check

g = prior.g


def head_controls(a, b):
    change = b.double() - a.double()
    pairs = change.reshape(len(a), -1, 2)
    v = torch.stack((pairs[:, :, 1], -pairs[:, :, 0]), -1).flatten(1)
    controls = {}
    stats = [change.norm(dim=1)]
    for name, s in zip(p.CONTROLS, (1, -1), strict=True):
        controls[name] = (a.double() + s * v).to(a.dtype)
        d = controls[name].double() - a.double()
        stats.extend((d.norm(dim=1), (d * change).sum(1)))
    return controls, torch.stack(stats, 1)


def gather_heads(a, b, mask, mode, control=None):
    z = (b if mask & 4 else a).clone()
    k = (b if mask & 1 else a)[:, 5] if control is None else control
    if mode == "swap":
        # Within-wording counterfactual uses the adjacent list on the same stem.
        k = k.reshape(-1, 2, 128).flip(1).flatten(0, 1)
    z[:, 5] = k
    return z


def gather_logits(a, b, mask):
    z = a.clone()
    if mask & 2:
        z[:, 1::2] = b[:, 1::2]
    if mask & 8:
        z[:, ::2] = b[:, ::2]
    return z


def prepare(layer, t):
    def capture(_, args):
        z = args[0].reshape(64, 64, 32, 128)
        t["heads"] = z[:, -1].roll(-17, 0).clone()

    def gains(_, args, out):
        t["z"] = out[:, -1].roll(-17, 0).clone()

    with ExitStack() as stack:
        stack.enter_context(
            layer.linear_attn.out_proj.register_forward_pre_hook(capture)
        )
        stack.enter_context(
            layer.attn_hyper_connection.block_inject_weight.register_forward_hook(gains)
        )
        t["roll"] = g.st.forward(layer, t["b"][1], t["roll"]).cpu()


def early(layer, t, other):
    a, b = t["heads"], other["heads"]
    z, u = t["z"], other["z"]
    controls, stats = head_controls(a[:, 5], b[:, 5])
    grid = layer.mlp.experts
    layer.mlp.experts = prior.ReusePrefix(grid)
    y0 = None
    tails = {}
    record = {"geometry": stats.tolist(), "logits": z.float().tolist(), "gains": {}}

    def run(mask, mode, kind=None):
        head = gather_heads(a, b, mask, mode, controls.get(kind))
        logits = gather_logits(z, u, mask)
        if kind == "undo":
            # Exchange all four sources, then exchange back with the saved inputs.
            head = gather_heads(gather_heads(a, b, 15, "swap"), a, 15, "clean")
            logits = gather_logits(gather_logits(z, u, 15), z, 15)
            check(head.equal(a) and logits.equal(z), "inverse")
        seen = []

        def intervene(_, args):
            x = args[0]
            y = x.clone().reshape(64, 64, 32, 128)
            check(y[:, -1].equal(a), "native projection input")
            y[:, -1] = head
            if mask == 0 and kind is None and mode == "swap":
                check(y.reshape_as(x).equal(g.exchange(x, "h5")), "head replica")
            seen.append("head")
            return (y.reshape_as(x),)

        def patch(_, args, out):
            check(out[:, -1].equal(z), "native logits")
            y = out.clone()
            y[:, -1] = logits
            return y

        def checkgain(_, args, out):
            gain = out[2][:, -1]
            check(gain.equal(2 * (logits / 4).sigmoid()), "target gains")
            tag = str(mask & 10)
            if tag not in record["gains"]:
                record["gains"][tag] = gain.float().tolist()
            seen.append("gain")

        with ExitStack() as stack:
            hc = layer.attn_hyper_connection
            stack.enter_context(hc.block_inject_weight.register_forward_hook(patch))
            stack.enter_context(hc.register_forward_hook(checkgain))
            stack.enter_context(
                layer.linear_attn.out_proj.register_forward_pre_hook(intervene)
            )
            y = g.st.forward(layer, t["b"][0], t["states"]["clean"])
        check(seen == ["gain", "head"], "single head and gain application")
        return y

    try:
        for mask in range(16):
            for mode in p.MODES:
                y = run(mask, mode)
                if y0 is None:
                    y0 = y
                    check(y.roll(17, 0).cpu().equal(t["roll"]), "native 38 rotation")
                check(y[:, :-1].equal(y0[:, :-1]), "immutable 38 prefix")
                tails[mask, mode] = y[:, -1].cpu()
        for kind in p.CONTROLS:
            for mode in p.MODES:
                y = run(0, mode, kind)
                check(y[:, :-1].equal(y0[:, :-1]), "control prefix")
                tails[kind, mode] = y[:, -1].cpu()
        restored = run(0, "clean", "undo")
        check(restored.equal(y0), "restoration 38")
        tails["undo", "undo"] = restored[:, -1].cpu()
        t.update(record=record, bank=tails, states={"clean": y0.cpu()})
    finally:
        layer.mlp.experts = grid


def assemble(t, other, host):
    # Resident state S is native to the chosen layer 38 bank. Prefix P is
    # native to the receiving layer 39 batch. The other four inputs vary freely.
    tails = {}
    for switched, source in ((False, t), (True, other)):
        for local in range(16):
            mask = p.mask_for(host, local, switched)
            for mode in p.MODES:
                tails[p.score_key(mask, mode)] = source["bank"][local, mode]
    for label in (*p.CONTROLS, "undo"):
        for mode in p.MODES if label != "undo" else ("undo",):
            tails[label + "." + mode] = t["bank"][label, mode]
    check(
        len(tails) == 69 and next(iter(tails)) == p.score_key(host * 63, "clean"),
        "all tails",
    )
    t["tails"] = tails


def late(layer, lm, head, t):
    # The previous replay verifies the restored vocabulary under native.clean.
    # Keep an explicit replica and compare to the native corner of each cube.
    first = next(iter(t["tails"]))
    check(first in ("00.clean", "63.clean"), "native corner")
    t["tails"] = {"native.clean": t["tails"][first], **t["tails"]}
    prior.late(layer, lm, head, t)
    scores = t["out"]["scores"]
    check(scores.pop("native.clean") == scores[first], "native score replica")


def positions_equal(a, b):
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(
            positions_equal(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, torch.Tensor):
        return a.equal(b)
    return a == b


def run(dest, packed, source, folder, job):
    path = dest / f"cube-{job}.json"
    ref = p.ROOT / "pivot-lexeme.json"
    check(
        dest.name == "pivot-401"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-cube-inputs.json") == p.spec()
        and g.port.capture.file_hash(ref) == p.PRIOR,
        "reference",
    )
    slots = []
    counters = [[0, 0, 0] for _ in range(38)]

    def encode(tok):
        seq, positions = prior.prev.prompts(tok, job, p.pairs())
        check(positions == [21, 27, 23], "tokens")
        for i, rows in enumerate(seq):
            check(
                all(
                    [q for q, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
                    == [27]
                    for a, b in zip(rows, seq[p.prev.partner(i)], strict=True)
                ),
                "reply only",
            )
        return seq

    def verify(layer):
        check(
            layer.ple is None
            and g.edit.digest(layer.attn_hyper_connection.block_inject_weight.weight)
            == p.INJECTION
            and g.edit.digest(layer.linear_attn.out_proj.weight) == p.OUTPUT,
            "parameter",
        )

    def step(layer, lm, head, i, t):
        if i < 38:
            fold.step(g, layer, lm, head, i, t, counters)
        elif i == 38:
            if not slots:
                verify(layer)
            prepare(layer, t)
            slots.append(t)
            if len(slots) == 16:
                for j, entry in enumerate(slots):
                    other = slots[p.prev.partner(j)]
                    a, b = entry["b"][0], other["b"][0]
                    check(
                        a["last"].equal(b["last"])
                        and all(
                            positions_equal(a["kw"].get(k), b["kw"].get(k))
                            for k in (
                                "position_ids",
                                "position_embeddings",
                                "cache_position",
                            )
                        ),
                        "positions",
                    )
                    early(layer, entry, other)
                verify(layer)
                for j, entry in enumerate(slots):
                    assemble(entry, slots[p.prev.partner(j)], (j // 2) % 2)
                for entry in slots:
                    del entry["bank"], entry["heads"], entry["z"]
                slots.clear()
        else:
            check(layer.ple is None, "no extra input")
            late(layer, lm, head, t)

    out = g.port.compute(packed, source, job, step, prompts=encode)
    out["fold"] = counters
    check(out["weights"]["source38"] == p.OUTPUT, "matrix")
    out.update(
        spec=p.spec(), prior=p.PRIOR, parameter=p.INJECTION, positions=[21, 27, 23]
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
