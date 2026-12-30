"""Intervene at one four-tap value edge at a time and check downstream restoration."""

from experiments.cale import pivot_inlet_gpu as inlet
from experiments.cale import pivot_kernel as p
from experiments.cale import pivot_stencil_gpu as s
from experiments.cale.causal_stats import check

g, base, arrow = s.g, s.base, s.arrow


def isolate(post, filtered, slot):
    out = post.clone()
    out[:, slot] = filtered[:, slot]
    return out


def compute(layer, t, u):
    pre, post, conv, read = s.capture(layer, t)
    x = t["heads"][:, 5]
    pair = s.swap(post, p.SLOTS)
    y = read(pair)
    edits = {
        "native.clean": x,
        "native.swap": arrow.peer(x),
        "all": read(arrow.peer(post)),
        "pair.only": y,
        "pair.omit": read(arrow.peer(pair)),
    }
    split, _, geometry = inlet.after(x, y, u)
    edits.update(split)
    turns = {"axis": geometry[:, 0].tolist(), "back": geometry[:, 1].tolist()}
    for k, positions in (("all", p.prev.ALL), ("pair", p.SLOTS)):
        variants, turns[k] = s.controls(post, positions)
        for name, v in variants.items():
            edits[k + "." + name] = read(v)
    for slot in p.SLOTS:
        for mask in range(1, 16):
            k = f"{slot}.{mask}"
            indices = p.taps(slot, mask)
            altered = s.swap(pre, indices)
            edge = isolate(post, conv(altered), slot)
            edits[k] = read(edge)
            if mask == 15:
                check(edge.equal(s.swap(post, (slot,))), "full filter window")
                back = isolate(edge, post, slot)
                check(back.equal(post) and read(back).equal(x), "restored edge")
            if k in p.ROTATE:
                variants, turns[k] = s.controls(pre, indices)
                for name, v in variants.items():
                    edits[k + "." + name] = read(isolate(post, conv(v), slot))
    check(
        read(s.swap(pair, p.SLOTS)).equal(x)
        and set(edits) == set(p.ARMS)
        and set(turns) == set(p.CONTROLS),
        "restoration",
    )
    return s.record(edits, turns, x, u)


def run(dest, packed, source, folder, job):
    axes = arrow.directions(p.ROOT)

    def operate(layer, slots):
        for t in slots:
            values, rec = compute(layer, t, axes[0].to(t["heads"].device))
            arrow.apply(layer, t, values, rec)

    base.execute(p, dest, packed, source, job, "kernel", 411, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
