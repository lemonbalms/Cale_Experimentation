"""Intervene at fixed MLP38 inputs and replay both branches of the final layer."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

from experiments.cale import pivot_elm_gpu as prev
from experiments.cale import pivot_grove as p
from experiments.cale.causal_stats import check

g, w = prev.g, prev.w


def movement(x, u, ids, panel):
    left, right = [ord(c) - 33 for c in panel]
    peer = g.s.peer(x)
    check(
        ((ids == left) | (ids == right)).all() and (g.s.peer(ids) != ids).all(),
        "ordered pairs",
    )
    sense = torch.where(ids == left, -1.0, 1.0).double()
    out = {p.NATIVE: x, p.FULL: peer}
    natural = (peer.double() - x.double()) @ u
    turns = {}
    projected = {}
    for key, step in (("core", natural), ("36", 36 * sense)):
        end = (x.double() + step[:, None] * u).to(x.dtype)
        rot, turns[key] = g.s.rotate(x, end)
        projected[key] = (((end.double() - x.double()) @ u) * sense).tolist()
        out[key] = end
        out.update({key + "." + s: v for s, v in rot.items()})
    return out, {"turns": turns, "projected": projected}


def assemble(a, b, routed, supplement):
    states = (a, b)

    def state(i):
        return states[int(bool(i))]

    def write(content, selection, shared, gate, gain):
        total = (
            routed[content, selection]
            + state(shared)["shared"] * state(gate)["gate"].sigmoid()
        )
        return b["res"] + w.product(total, gain)

    cells = {}
    for m in range(16):
        x, y, s, t = [(m >> i) & 1 for i in range(4)]
        cells[str(m)] = write(x, y, s, s, state(t)["gain"])
    if supplement:
        cells["shared_value"] = write(1, 1, 0, 1, b["gain"])
        cells["shared_gate"] = write(1, 1, 1, 0, b["gain"])
        for j in range(4):
            z = b["gain"].clone()
            z[:, j] = a["gain"][:, j]
            cells[f"gain_{j}"] = write(1, 1, 1, 1, z)
    return cells


def factorial(grid, a, b, key):
    routed = {(0, 0): a["routed"], (1, 1): b["routed"]}
    for x, y in ((0, 1), (1, 0)):
        value, route = (a, b) if not x else (b, a)
        routed[x, y] = w.prior.tally.fixed(
            grid.ex, value["x"], route["ids"], route["weight"]
        )
    cells = assemble(a, b, routed, key in p.LEVELS)
    controls = {}
    if key in p.LEVELS:
        for k, bit in p.BLOCKS.items():
            rot, controls[k] = g.s.rotate(cells["15"], cells[str(15 ^ bit)])
            cells.update({k + "." + s: y for s, y in rot.items()})
    check(tuple(cells) == p.arms(key), "factor coverage")
    return {k: v.cpu() for k, v in cells.items()}, controls


def early(layer, t, i, vectors):
    events = []
    panel = p.PANELS[i // 8]

    def build(x, ids, index):
        u = g.axis(torch.tensor(vectors[panel], device=x.device, dtype=torch.float64))
        return movement(x, u, ids, panel)

    def record(_, args, out):
        events.append({"res": out[1][:, -1].clone(), "gain": out[2][:, -1].clone()})

    def last(x):
        return x.reshape(64, 64, -1)[:, -1].contiguous()

    def grab(k):
        def hook(_, args, out):
            events[-1][k] = last(out)

        return hook

    class Capture(w.prior.ReusePrefix):
        def forward(self, x, idx, w):
            y = super().forward(x, idx, w)
            events[-1].update(x=last(x), ids=last(idx), weight=last(w), routed=last(y))
            return y

    with (
        layer.mlp_hyper_connection.register_forward_hook(record),
        layer.mlp.shared_expert.register_forward_hook(grab("shared")),
        layer.mlp.shared_expert_gate.register_forward_hook(grab("gate")),
        layer.mlp.register_forward_hook(grab("total")),
        patch.object(w.prior, "ReusePrefix", Capture),
        patch.object(w.p, "SOURCES", p.SOURCES),
    ):
        w.early(layer, t, i, p, build)
    check(
        len(events) == len(p.ARMS) + 1
        and all(x.equal(events[-1][k]) for k, x in events[0].items()),
        "route and state undo",
    )
    t["cross"] = {}
    removal = {}
    routes = {}
    held = t.pop("held")
    for k, b in zip(p.ARMS, events[:-1], strict=True):
        check(
            (b["routed"] + b["shared"] * b["gate"].sigmoid()).equal(b["total"]),
            "routed and shared",
        )
        if k != p.FULL:
            routes[k] = {"ids": b["ids"].tolist(), "weight": b["weight"].tolist()}
        if k in p.SOURCES:
            bank, control = factorial(layer.mlp.experts, events[0], b, k)
            check(
                bank["0"].equal(held[k]) and bank["15"].equal(t["tails"][k]),
                "exact endpoints",
            )
            t["cross"][k] = bank
            if control:
                removal[k] = control
    t["record"].update(removal=removal, routes=routes)
    t["panel"] = panel
    t["frame"] = i


def compact(score, panel, first):
    # Store the two endpoint logits, first-item logit, full top two IDs and scores.
    a, b = [ord(c) - 65 for c in panel]
    return [
        [letters[a], letters[b], letters[j], *top, *values]
        for letters, top, values, j in zip(
            score["letters"], score["top"], score["values"], first, strict=True
        )
    ]


def late(layer, lm, head, t):
    batch = t["b"][0]
    h = t["states"]["clean"].clone()
    first = (batch["x"][:, 40] - 32).tolist()
    check(
        min(first) >= 0 and max(first) < 26 and (batch["last"] == 63).all(),
        "list positions",
    )
    grid = layer.mlp.experts
    layer.mlp.experts = w.prior.ReusePrefix(grid)
    ref = {}
    bank = t.pop("cross")
    results = {}

    def forward(held=False, capture=False):
        with ExitStack() as stack:
            w.hooks(stack, layer, ref, 0 if held else 7, capture)
            y = w.g.st.forward(layer, batch, h)
        if not capture:
            check(y[:, :-1].equal(original[:, :-1]), "39 prefix")
        return y

    try:
        original = forward(capture=True)
        base = w.g.base.output(lm, head, original, batch)
        direct = w.product(ref["attn"], ref["attn_gain"])
        final = w.product(ref["mlp"], ref["mlp_gain"])
        for key, cells in bank.items():
            both = {}
            for label, tail in cells.items():
                h[:, -1] = tail
                fixed = tail.to(direct.device) + direct + final
                if label in ("0", "15"):
                    check(forward(held=True)[:, -1].equal(fixed), "clamped 39 products")

                def read(x):
                    z = lm.hyper_connection_mixer(x[:, None])[:, 0]
                    return compact(g.iris.m.score(head, z), t["panel"], first)

                live = forward()
                both[label] = [read(fixed), read(live[:, -1])]
            results[key] = both
        h[:, -1] = t["tails"][p.NATIVE]
        check(forward().equal(original), "39 restored")
    finally:
        layer.mlp.experts = grid
    w.late_native(layer, lm, head, t)
    scores = t["out"]["scores"]
    check(
        tuple(scores) == p.ARMS
        and scores[p.NATIVE] == base
        and all(
            results[k]["15"][1] == compact(scores[k], t["panel"], first)
            for k in p.SOURCES
        ),
        "natural reopening",
    )
    t["out"].update(cross=results)
    if t["frame"] % 4 == 3:
        print("verified frames", t["frame"] + 1, flush=True)


def run(dest, packed, source, folder, job):
    vectors = g.iris.r.data()

    def operate(layer, slots):
        for i, t in enumerate(slots):
            early(layer, t, i, vectors)

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", late),
    ):
        g.base.execute(p, dest, packed, source, job, "grove", 433, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
