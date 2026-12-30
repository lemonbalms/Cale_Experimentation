"""Decompose the C-row effect with a native 404 clamp and exact write restoration."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

from experiments.cale import pivot_alder as p
from experiments.cale import pivot_alder_extend as wide
from experiments.cale.causal_stats import check

oak = wide.oak
a, g, w, s = oak.a, oak.g, oak.w, oak.s


def cross(r, shared, expert):
    return r["res"] + w.product(
        expert["routed"] + shared["shared"] * shared["gate"].sigmoid(), expert["gain"]
    )


def tails(x, y):
    return [
        cross(y if j & 1 else x, y if j & 2 else x, y if j & 4 else x) for j in range(8)
    ]


def assemble(states, proj, trial):
    x = states[p.NATIVE]

    def hold(origin, donor):
        mid = origin["mid"].clone()
        mid[:, p.TARGET] = donor["mid"][:, p.TARGET]
        return {**origin, "shared": s.project(proj, mid)}

    output = {}
    for key in p.SOURCES:
        b = states[key]
        check(cross(b, b, b).cpu().equal(trial["tails"][key]), "restored channel")
        grid = tails(x, hold(b, x))
        check(
            grid[0].cpu().equal(trial["tails"][p.NATIVE])
            and grid[-1].cpu().equal(trial["drop"][key]),
            "38 closure",
        )
        grid.append(cross(x, hold(x, b), x))
        output[key] = torch.stack(grid).cpu()
    return output


def prepare(layer, t, i, vectors):
    # Capture exactly the intermediate states for which Oak validates the endpoints.
    collect = s.capture
    events = []

    def retain(*args):
        recorded = collect(*args)
        events.append(recorded)
        return recorded

    with patch.object(s, "capture", retain):
        oak.prepare(layer, t, i, vectors)
    check(len(events) == 1, "one state set")
    t["factor"] = assemble(events.pop(), layer.mlp.shared_expert.down_proj, t)


def top_without_c(y):
    scores = y.clone()
    scores[:, 34] = -torch.inf
    return scores.float().topk(2)


def check_ranks(full, other):
    # Even if the top two tie, this preserves their scores and all strict winners.
    z = torch.cat((other.values, full[:, 34:35].float()), dim=1)
    best = z.topk(2).values
    actual = full.float().topk(2)
    won = torch.where(z[:, 2] > z[:, 0], 34, other.indices[:, 0])
    check(
        torch.isfinite(full).all()
        and best.equal(actual.values)
        and ((best[:, 0] == best[:, 1]) | (won == actual.indices[:, 0])).all(),
        "exact top ranks",
    )


def score(head, mixed, first, edits):
    base = a.raw(head, mixed)
    excluded = top_without_c(base)
    check_ranks(base, excluded)
    values = [
        base[:, 32:36].float(),
        base.gather(1, first[:, None]).float(),
        excluded.indices.float(),
        excluded.values,
    ]
    for key in p.EDITS:
        with oak.component(head, 34, *edits[key]):
            out = a.raw(head, mixed)
            check_ranks(out, excluded)
            values.append(out[:, 34:35].float().clone())
            out[:, 34] = base[:, 34]
            check(out.equal(base), "unchanged outside C")
    check(a.raw(head, mixed).equal(base), "component undo")
    return torch.cat(values, 1).tolist()


def endpoint(x, y):
    return x[0:5] == y["original"][:5] and all(
        x[j] == y[k][2] for j, k in enumerate(p.EDITS, 9)
    )


def late(layer, lm, head, t, artifacts):
    first = t["b"][0]["x"][:, 40].to(head.weight.device).long()
    rows, undo, info = artifacts
    check(
        head.bias is None and oak.fit.digest(head.weight[34]) == info["row"],
        "old decoder",
    )
    bank = {
        k: (v, u)
        for k, v, u in zip(
            p.old.EDITS, rows.to(first.device), undo.to(first.device), strict=True
        )
    }
    h = t["states"]["clean"].clone()

    def forward(tail):
        h[:, -1] = tail
        ref = {}
        with ExitStack() as stack:
            w.hooks(stack, layer, ref, 7, True)
            y = w.g.st.forward(layer, t["b"][0], h)
        att = w.product(ref["attn"], ref["attn_gain"])
        mlp = w.product(ref["mlp"], ref["mlp_gain"])
        check((h[:, -1].to(y.device) + att + mlp).equal(y[:, -1]), "39 closure")
        return y, att, mlp

    def observe(state):
        return score(head, lm.hyper_connection_mixer(state[:, None])[:, 0], first, bank)

    saved = layer.mlp.experts
    layer.mlp.experts = w.prior.ReusePrefix(saved)
    fact = {}
    try:
        plain, u, v = forward(t["tails"][p.NATIVE])
        native = observe(plain[:, -1])
        for k, grid in t.pop("factor").items():
            live = []
            for j, tail in enumerate(grid):
                y, att, mlp = forward(tail)
                check(y[:, :-1].equal(plain[:, :-1]), "fixed 39 prefix")
                if j == 7:
                    r, sig = att, mlp
                live.append(observe(y[:, -1]))
            cube = []
            rows38 = grid.to(first.device)
            for j in range(32):
                value = rows38[j & 7] + (r if j & 8 else u) + (sig if j & 16 else v)
                cube.append(observe(value))
            check(native == live[0] == cube[0] and live[7] == cube[-1], "39 endpoints")
            fact[k] = {"frozen": cube, "recomputed": live}
        check(forward(t["tails"][p.NATIVE])[0].equal(plain), "restored 39")
    finally:
        layer.mlp.experts = saved
    oak.late(layer, lm, head, t, artifacts)
    for k, out in fact.items():
        for hidx, tag in ((0, p.NATIVE), (31, k)):
            known = t["out"]["readout"][tag]["native" if not hidx else "drop"]
            for i, x in enumerate(out["frozen"][hidx]):
                check(
                    x[:5] == known["original"][i][:5]
                    and x[9] == known["protected"][i][2],
                    "original and protected endpoint",
                )
                if k in p.SWAPS or not hidx:
                    check(
                        endpoint(x, {q: y[i] for q, y in known.items()}),
                        "control endpoints",
                    )
    t["out"]["factor"] = fact


def run(dest, packed, source, folder, job):
    wide.frozen(folder)
    execute = g.base.execute
    original = oak.prepare

    def wrap(layer, t, i, vectors):
        with patch.object(oak, "prepare", original):
            prepare(layer, t, i, vectors)

    def apply(plan, out, packed, source, job, key, idx, prior, operate):
        def finish(layer, lm, head, t):
            late(layer, lm, head, t, artifacts)

        with patch.object(w.prior, "late", finish):
            return execute(
                p.study(0), out, packed, source, job, p.KEYS[0], 457, prior, operate
            )

    artifacts = oak.fit.read(folder)
    with patch.object(g.base, "execute", apply), patch.object(oak, "prepare", wrap):
        oak.run(dest, packed, source, folder, job)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
