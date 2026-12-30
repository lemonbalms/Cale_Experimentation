"""Run the original gated norm and independently block and reopen the predicted scalar."""

import torch

from experiments.cale import pivot_arrow_gpu as arrow
from experiments.cale import pivot_inlet as p
from experiments.cale.causal_stats import check

base, g = arrow.base, arrow.g


def last(v):
    return v.reshape(64, 64, 32, 128)[:, -1, 5]


def write(v, new):
    # The residual path may use a non-contiguous view.
    z = v.contiguous().clone()
    last(z).copy_(new)
    return z


def before(x):
    donor = arrow.peer(x)
    plus, minus, gram = arrow.rotate(x, donor)
    return {"move": donor, "turn_plus": plus, "turn_minus": minus}, gram


def after(x, y, u):
    a, b, d = arrow.divide(x, y, u)
    plus, minus, front = arrow.rotate(x, a)
    pa, ma, back = arrow.rotate(y, b)
    return (
        {
            "axis": a,
            "rest": b,
            "plus": plus,
            "minus": minus,
            "back_plus": pa,
            "back_minus": ma,
        },
        d,
        torch.stack((front, back), 1),
    )


def path(layer, t, axes):
    op = layer.linear_attn
    x = t["heads"][:, 5]
    edits, rec = arrow.changes(x, axes)
    grid = layer.mlp.experts
    layer.mlp.experts = base.cube.prior.ReusePrefix(grid)
    tails = {}
    raw = {}

    def run(inputs, expected=None, replace=None):
        captured = []

        def source(_, args):
            check(len(args) == 2, "norm arity")
            out = []
            for name, z in zip(p.SOURCES, args, strict=True):
                q = last(z)
                if name not in raw:
                    raw[name] = q.clone()
                check(q.equal(raw[name]), "native norm input")
                out.append(write(z, inputs[name]) if name in inputs else z)
            captured.append("input")
            return tuple(out)

        def sink(_, args):
            value = args[0]
            check(len(captured) == 1, "one norm")
            a = last(value).clone()
            captured.append(a)
            if expected is not None:
                check(a.equal(expected), "head identity")
            if inputs:
                z = value.reshape(64, 64, 32, 128)[:, -1].clone()
                z[:, 5] = x
                check(z.equal(t["heads"]), "other heads")
            if replace is not None:
                return (write(value, replace),)

        with (
            op.norm.register_forward_pre_hook(source),
            op.out_proj.register_forward_pre_hook(sink),
        ):
            result = g.st.forward(layer, t["b"][0], t["states"]["clean"])
        check(len(captured) == 2, "hook calls")
        return result, captured[-1]

    def save(key, h):
        check(h[:, :-1].equal(native[:, :-1]), "unchanged prefix")
        tails[key] = h[:, -1].cpu()

    try:
        native, _ = run({}, x)
        check(native.roll(17, 0).cpu().equal(t["roll"]), "native 38")
        save("native.clean", native)
        both = {k: arrow.peer(v) for k, v in raw.items()}
        full, _ = run(both, edits["native.swap"])
        replay, _ = run({}, x, edits["native.swap"])
        check(full.equal(replay), "both inputs give the whole head")
        save("native.swap", full)
        for k in p.prev.ARMS[2:]:
            h, _ = run({}, x, edits[k])
            save(k, h)
        for name in p.SOURCES:
            changes, gram = before(raw[name])
            changed = {name: changes["move"]}
            moved, y = run(changed)
            save(name + ".move", moved)
            for label in ("turn_plus", "turn_minus"):
                h, _ = run({name: changes[label]})
                save(name + "." + label, h)
            parts, d, turns = after(x, y, axes[0])
            rec[name] = {
                "input": gram.tolist(),
                "change": d.tolist(),
                "turns": turns.tolist(),
            }
            for label, a in parts.items():
                h, _ = run(changed, y, a)
                save(name + "." + label, h)
            closed, _ = run(changed, y, x)
            check(closed.equal(native), "complete mediator clamp")
            reopened, _ = run(changed, y)
            check(reopened.equal(moved), "source reopened")
        restored, _ = run({k: arrow.peer(v) for k, v in both.items()}, x)
        check(restored.equal(native) and tuple(tails) == p.ARMS, "undo both")
        tails["undo.undo"] = restored[:, -1].cpu()
        t.update(record=rec, tails=tails, states={"clean": native.cpu()})
    finally:
        layer.mlp.experts = grid


def run(dest, packed, source, folder, job):
    axes = arrow.directions(p.ROOT)

    def operate(layer, slots):
        for t in slots:
            path(layer, t, axes.to(t["heads"].device))

    base.execute(p, dest, packed, source, job, "inlet", 408, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
