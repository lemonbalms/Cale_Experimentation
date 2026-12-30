"""Cross the edges into MLP 39 and replay its writes with the original decoder."""

from contextlib import ExitStack
from unittest.mock import patch

from experiments.cale import pivot_alder_gpu as alder
from experiments.cale import pivot_larch as p
from experiments.cale.causal_stats import check

oak, g, w = alder.oak, alder.g, alder.w


def prepare(layer, t, i, vectors, original=oak.prepare):
    with patch.object(oak, "prepare", original):
        alder.prepare(layer, t, i, vectors)
    # Only the carry moves. The complete MLP38 write is native.
    t["carry"] = {k: grid[1].clone() for k, grid in t.pop("factor").items()}


def capture(layer, batch, h, donor=None):
    ref = {}

    def last(v):
        return v.reshape(64, 64, -1)[:, -1].contiguous()

    def routes(_, args, out):
        x, ids, weight = args
        ref.update(x=last(x), ids=last(ids), weight=last(weight), routed=last(out))

    def grab(name):
        def hook(_, args, out):
            ref[name] = last(out)

        return hook

    def before(_, args, out):
        check(args[0].equal(out[1]), "MLP residual identity")
        ref["z"] = out[1][:, -1].clone()

    with ExitStack() as stack:
        if donor is not None:
            # Override only the attention content and gain at the readout token.
            w.hooks(stack, layer, donor, 5, False)
        w.hooks(stack, layer, ref, 7, True)
        stack.enter_context(layer.mlp_hyper_connection.register_forward_hook(before))
        stack.enter_context(layer.mlp.experts.register_forward_hook(routes))
        stack.enter_context(
            layer.mlp.shared_expert.register_forward_hook(grab("shared"))
        )
        stack.enter_context(
            layer.mlp.shared_expert_gate.register_forward_hook(grab("gate"))
        )
        y = w.g.st.forward(layer, batch, h)
    ref["attention"] = w.product(ref["attn"], ref["attn_gain"])
    ref["write"] = w.product(ref["mlp"], ref["mlp_gain"])
    check(
        (h[:, -1].to(y.device) + ref["attention"]).equal(ref["z"])
        and (ref["z"] + ref["write"]).equal(y[:, -1]),
        "exact residual writes",
    )
    check(
        (ref["routed"] + ref["shared"] * ref["gate"].sigmoid()).equal(ref["mlp"]),
        "expert sum",
    )
    if donor is not None:
        check(
            all(donor[k].equal(ref[k]) for k in ("attn", "attn_gain", "attention")),
            "attention intervention",
        )
    return y, ref


def crossed(ref, z, m):
    return ref[z]["z"] + w.product(ref[m & 3]["mlp"], ref[m >> 2]["mlp_gain"])


def decompose(ex, plain, changed):
    choices = (plain, changed)
    routes = {(0, 0): plain["routed"], (1, 1): changed["routed"]}
    for a, b in ((0, 1), (1, 0)):
        v, r = choices[a], choices[b]
        routes[a, b] = w.prior.tally.fixed(ex, v["x"], r["ids"], r["weight"])
    items = []
    for mask in range(8):
        shared = choices[mask >> 2]
        items.append(
            routes[mask & 1, (mask >> 1) & 1]
            + shared["shared"] * shared["gate"].sigmoid()
        )
    check(
        items[0].equal(plain["mlp"]) and items[7].equal(changed["mlp"]),
        "expert endpoints",
    )
    return items


def record(ref, ex, observe):
    values = {}
    for z in (0, 3, 1, 2):
        for m in range(16) if z in (0, 3) else (0, 5 * z, 15):
            values[f"z{z}.m{m}"] = observe(crossed(ref, z, m))
    for q in range(4):
        check(
            crossed(ref, q, 5 * q).equal(ref[q]["z"] + ref[q]["write"]),
            "natural crossing",
        )
    bank = {q: decompose(ex, ref[0], ref[q]) for q in (1, 2, 3)}
    for z, q in p.ROUTES:

        def merge(value, z=z):
            return ref[z]["z"] + w.product(value, ref[z]["mlp_gain"])

        for m in range(1, 7):
            values[f"z{z}.q{q}.e{m}"] = observe(merge(bank[q][m]))
        check(
            merge(bank[q][0]).equal(crossed(ref, z, 4 * z))
            and merge(bank[q][7]).equal(crossed(ref, z, 4 * z + q)),
            "expert write restoration",
        )
    rotations = {}
    for q in (1, 2, 3):
        turned, rotations[str(q)] = g.s.rotate(ref[0]["write"], ref[q]["write"])
        for side, y in turned.items():
            values[f"q{q}.{side}"] = observe(ref[0]["z"] + y)
    check(tuple(values) == p.NAMES + p.MIXES + p.NULLS, "all paths")
    return {
        "scores": values,
        "rotations": rotations,
        "routes": [
            {"ids": a["ids"].tolist(), "weights": a["weight"].tolist()} for a in ref
        ],
    }


def late(layer, lm, head, t, artifacts):
    first = t["b"][0]["x"][:, 40].to(head.weight.device).long()
    rows, undo, info = artifacts
    check(oak.fit.digest(head.weight[34]) == info["row"], "decoder identity")
    edits = {
        k: (v, u)
        for k, v, u in zip(
            oak.p.EDITS, rows.to(first.device), undo.to(first.device), strict=True
        )
    }
    h = t["states"]["clean"].clone()

    def forward(tail, donor=None):
        h[:, -1] = tail
        return capture(layer, t["b"][0], h, donor)

    def observe(y):
        z = lm.hyper_connection_mixer(y[:, None])[:, 0]
        return alder.score(head, z, first, edits)

    table = {}
    saved = layer.mlp.experts
    layer.mlp.experts = w.prior.ReusePrefix(saved)
    try:
        native = t["tails"][p.NATIVE]
        original, x = forward(native)
        ref0 = observe(original[:, -1])
        for k, tail in t.pop("carry").items():
            full, both = forward(tail)
            direct, d = forward(tail, x)
            via, a = forward(native, both)
            check(
                all(y[:, :-1].equal(original[:, :-1]) for y in (full, direct, via)),
                "unchanged prefix",
            )
            check(
                (tail.to(first.device) + x["attention"]).equal(d["z"])
                and (native.to(first.device) + both["attention"]).equal(a["z"]),
                "edge identity",
            )
            grid = record((x, d, a, both), saved.ex, observe)
            check(grid["scores"]["z0.m0"] == ref0, "native output")
            for q, y in enumerate((direct, via, full), 1):
                check(
                    grid["scores"][f"z{q}.m{5 * q}"] == observe(y[:, -1]),
                    "live crossover",
                )
            table[k] = grid
        restored, back = forward(native)
        check(
            restored.equal(original) and all(back[k].equal(v) for k, v in x.items()),
            "layer undo",
        )
    finally:
        layer.mlp.experts = saved
    oak.late(layer, lm, head, t, artifacts)
    known = t["out"]["readout"][p.NATIVE]["native"]
    check(
        all(
            alder.endpoint(x, {k: v[i] for k, v in known.items()})
            for i, x in enumerate(ref0)
        ),
        "reference decoder",
    )
    t["out"]["edges"] = table


def run(dest, packed, source, folder, job):
    alder.wide.frozen(folder)
    execute = g.base.execute
    artifacts = oak.fit.read(folder)

    def apply(plan, out, packed, source, job, key, idx, prior, operate):
        check(plan is oak.p and key == "oak" and idx == 453, "same base experiment")

        def finish(layer, lm, head, t):
            late(layer, lm, head, t, artifacts)

        with patch.object(w.prior, "late", finish):
            return execute(p, out, packed, source, job, "larch", 461, prior, operate)

    with patch.object(g.base, "execute", apply), patch.object(oak, "prepare", prepare):
        oak.run(dest, packed, source, folder, job)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
