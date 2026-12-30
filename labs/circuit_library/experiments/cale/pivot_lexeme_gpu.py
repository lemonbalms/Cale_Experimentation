"""Donor intervention into the two gain rows, rerunning the final two layers."""

import json
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from experiments.cale import full, preflight
from experiments.cale import pivot_lexeme as p
from experiments.cale import pivot_phrase_gpu as prev
from experiments.cale import pivot_tally_gpu as tally
from experiments.cale.causal_stats import check

g = prev.g


def variants(x, z, w, index):
    # Only edges from this input into the two specified rows will be changed.
    sl = slice(index * 2048, (index + 1) * 2048)
    a = x[:, sl].double()
    delta = z[:, sl].double() - a
    d = w[1, sl].double() - w[3, sl].double()
    scalar = delta @ d
    axis = scalar[:, None] * d[None, :] / d.square().sum()
    q = axis.reshape(len(x), -1, 2)
    perp = torch.stack((q[:, :, 1], -q[:, :, 0]), -1).flatten(1)
    check(
        torch.allclose(axis.norm(dim=1), perp.norm(dim=1), rtol=1e-9, atol=1e-9)
        and (axis * perp).sum(1).abs().max() < 1e-8
        and torch.allclose(axis @ d, scalar, atol=1e-8, rtol=1e-9),
        "axis",
    )
    choices = {"native": x, "whole": z, "block": x.clone(), "rest": z.clone()}
    choices["block"][:, sl] = z[:, sl]
    choices["rest"][:, sl] = x[:, sl]
    for k, v in (
        ("axis", axis),
        ("residual", delta - axis),
        ("plus", perp),
        ("minus", -perp),
    ):
        y = x.clone()
        y[:, sl] = (a + v).to(x.dtype)
        choices[k] = y
    undo = choices["block"].clone()
    undo[:, sl] = x[:, sl]
    check(undo.equal(x) and tuple(choices) == p.EDITS, "block restoration")
    offset = {k: y[:, sl].double() - a for k, y in choices.items()}
    stats = torch.stack(
        [
            scalar / 4,
            delta.norm(dim=1),
            axis.norm(dim=1),
            offset["axis"].norm(dim=1),
            offset["plus"].norm(dim=1),
            offset["minus"].norm(dim=1),
            (offset["axis"] * offset["plus"]).sum(1),
            (offset["axis"] * offset["minus"]).sum(1),
        ],
        1,
    )
    return {**choices, "undo": undo}, stats


class ReusePrefix(torch.nn.Module):
    """Cache only verified unchanged prefix routes. Re-evaluate all 64 final tokens."""

    def __init__(self, grid):
        super().__init__()
        self.grid = grid
        self.memo = None

    def forward(self, x, idx, w):
        args = [a.unflatten(0, (64, 64)) for a in (x, idx, w)]
        prefix = [a[:, :-1] for a in args]
        last = tally.fixed(self.grid.ex, *(v[:, -1].contiguous() for v in args))
        if self.memo is None:
            y = self.grid(x, idx, w).unflatten(0, (64, 64))
            check(y[:, -1].equal(last), "repacked expert outputs")
            self.memo = [v.clone() for v in prefix], y.clone()
        else:
            ref, y = self.memo
            check(
                all(a.equal(b) for a, b in zip(prefix, ref, strict=True)),
                "expert inputs and routes",
            )
            y = y.clone()
            y[:, -1] = last
        return y.flatten(0, 1)


def prepare(layer, t):
    def read(_, args, out):
        t["x"] = args[0][:, -1].roll(-17, 0).clone()
        t["z"] = out[:, -1].roll(-17, 0).clone()
        backend = torch.backends.cuda.matmul
        before = backend.allow_bf16_reduced_precision_reduction
        try:
            backend.allow_bf16_reduced_precision_reduction = False
            t["precise"] = (
                F.linear(
                    args[0], layer.attn_hyper_connection.block_inject_weight.weight
                )[:, -1]
                .roll(-17, 0)
                .clone()
            )
        finally:
            backend.allow_bf16_reduced_precision_reduction = before
        check(
            backend.allow_bf16_reduced_precision_reduction == before,
            "precision restored",
        )
        t["reduced"] = bool(before)

    with layer.attn_hyper_connection.block_inject_weight.register_forward_hook(read):
        t["roll"] = g.st.forward(layer, t["b"][1], t["roll"]).cpu()


def early(layer, t, other):
    grid = layer.mlp.experts
    layer.mlp.experts = ReusePrefix(grid)
    h = t["states"]["clean"]
    weight = layer.attn_hyper_connection.block_inject_weight.weight
    choices, stats = variants(t["x"], other["x"], weight, p.BLOCK - 1)
    diff = weight[1].double() - weight[3].double()
    pair = diff.reshape(-1, 2)
    rot = torch.stack((-pair[:, 1], pair[:, 0]), 1).flatten()
    block = (
        t["x"].double()[:, None, :] * torch.stack([diff, rot])[None, :, :]
    ).reshape(64, 2, 4, -1).sum(-1) / 4
    rec = {
        "controlled": t["precise"].float().tolist(),
        "reduced": t["reduced"],
        "block": block.tolist(),
        "geometry": stats.tolist(),
        "gains": {},
        "logits": {},
    }
    tails = {}

    def run(k, mode):
        seen = []

        def apply(_, args, out):
            check(
                args[0][:, -1].equal(t["x"]) and out[:, -1].equal(t["z"]),
                "unchanged recipient",
            )
            u = args[0].clone()
            u[:, -1] = choices[k]
            altered = F.linear(u, weight)[:, -1]
            if k in ("native", "whole", "undo"):
                check(
                    altered.equal((other if k == "whole" else t)["z"]),
                    "donor projection",
                )
            y = out.clone()
            y[:, -1, 1::2] = altered[:, 1::2]
            seen.append(y[:, -1].clone())
            return y

        def head(_, args):
            return (g.exchange(args[0], mode),)

        def gain(_, args, out):
            check(
                len(seen) == 1 and (2 * (seen[0] / 4).sigmoid()).equal(out[2][:, -1]),
                "gain transfer",
            )
            seen.append(out[2][:, -1].clone())

        with ExitStack() as stack:
            op = layer.attn_hyper_connection
            stack.enter_context(op.block_inject_weight.register_forward_hook(apply))
            stack.enter_context(op.register_forward_hook(gain))
            if mode != "clean":
                stack.enter_context(
                    layer.linear_attn.out_proj.register_forward_pre_hook(head)
                )
            y = g.st.forward(layer, t["b"][0], h)
        check(len(seen) == 2, "one projection")
        logits, gains = (v.float().tolist() for v in seen)
        if k != "undo" and mode == "clean":
            rec["logits"][k] = logits
            rec["gains"][k] = gains
        else:
            ref = "native" if k == "undo" else k
            check(
                logits == rec["logits"][ref] and gains == rec["gains"][ref],
                "fixed coefficients",
            )
        return y

    try:
        native = None
        for k in (*p.EDITS, "undo"):
            for mode in p.HEADS if k != "undo" else ("undo",):
                y = run(k, mode)
                if native is None:
                    native = y
                    check(y.roll(17, 0).cpu().equal(t["roll"]), "layer 38 rotation")
                check(y[:, :-1].equal(native[:, :-1]), "prefix 38")
                if k == "undo":
                    check(y.equal(native), "exact restoration 38")
                tails[k + "." + mode] = y[:, -1].cpu()
        t.update(record=rec, tails=tails, states={"clean": native.cpu()})
    finally:
        layer.mlp.experts = grid


def late(layer, lm, head, t):
    rolled = g.st.forward(layer, t["b"][1], t.pop("roll"))
    grid = layer.mlp.experts
    layer.mlp.experts = ReusePrefix(grid)
    rec = t.pop("record")
    scores = {}
    native = None
    try:
        h = t["states"].pop("clean")
        for k, tail in t.pop("tails").items():
            h[:, -1] = tail
            y = g.st.forward(layer, t["b"][0], h)
            s = g.base.output(lm, head, y, t["b"][0])
            if native is None:
                native = y
                z = g.base.output(lm, head, rolled, t["b"][1])
                check(
                    y.roll(17, 0).equal(rolled)
                    and all(v[-17:] + v[:-17] == z[k0] for k0, v in s.items()),
                    "rotation 39",
                )
            check(y[:, :-1].equal(native[:, :-1]), "prefix 39")
            if k == "undo.undo":
                check(y.equal(native) and s == scores["native.clean"], "restoration 39")
            else:
                scores[k] = s
        t["out"] = {**rec, "scores": scores}
    finally:
        layer.mlp.experts = grid


def run(dest, packed, source, folder, job):
    path = dest / f"lexeme-{job}.json"
    ref = p.ROOT / "pivot-phrase.json"
    check(
        dest.name == "pivot-400"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-lexeme-inputs.json") == p.spec()
        and g.port.capture.file_hash(ref) == p.PRIOR,
        "reference",
    )
    prior = preflight.read(ref)
    check(
        (p.TOKEN, p.BLOCK)
        == (prior["selection"]["token"], prior["selection"]["block"]),
        "frozen site",
    )
    slots = []

    def encode(tok):
        seq, positions = prev.prompts(tok, job, p.pairs())
        check(positions == prior["positions"], "word")
        for i, rows in enumerate(seq):
            j = p.partner(i)
            target = positions[int(p.TOKEN == "reply")]
            check(
                all(
                    [q for q, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
                    == [target]
                    for a, b in zip(rows, seq[j], strict=True)
                ),
                "single donor token",
            )
        return seq

    def step(layer, lm, head, i, t):
        if i < 38:
            g.port.step(layer, lm, head, i, t)
        elif i == 38:
            prepare(layer, t)
            slots.append(t)
            if len(slots) == 16:
                weight = layer.attn_hyper_connection.block_inject_weight.weight
                check(
                    g.edit.digest(weight) == p.WEIGHT
                    and weight.dtype == torch.bfloat16
                    and weight.shape == (4, 8192),
                    "injection weights",
                )
                for j, entry in enumerate(slots):
                    early(layer, entry, slots[p.partner(j)])
                check(g.edit.digest(weight) == p.WEIGHT, "weights unchanged")
                for entry in slots:
                    del entry["x"], entry["z"]
                slots.clear()
        else:
            late(layer, lm, head, t)

    out = g.port.compute(packed, source, job, step, prompts=encode)
    out.update(
        spec=p.spec(),
        prior=p.PRIOR,
        parameter=p.WEIGHT,
        positions=prior["positions"],
        site=[p.TOKEN, p.BLOCK],
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
