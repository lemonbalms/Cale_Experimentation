"""Trace content, addressing, and query through the original 64-token scan."""

import sys
from unittest.mock import patch

from experiments.cale import pivot_arrow_gpu as arrow
from experiments.cale import pivot_deposit as p
from experiments.cale.causal_stats import check

g, base = arrow.g, arrow.base


def select(x, i, single):
    # Only the recipient's chosen edge is sent to the following projection.
    y = arrow.peer(x) if not single else x.clone()
    y[:, i] = arrow.peer(x[:, i]) if single else x[:, i]
    return y


def swap_final(x):
    z = x.clone()
    z[:, -1] = arrow.peer(x[:, -1])
    return z


def collect(layer, t):
    op = layer.linear_attn
    owner = sys.modules[type(op).__module__]
    scan = owner.torch_chunk_gated_delta_rule
    cache = {}

    def record(q, k, v, *, g, beta, **kw):
        check(
            not cache
            and kw.get("use_qk_l2norm_in_kernel")
            and kw.get("initial_state") is None
            and kw.get("cu_seqlens") is None
            and not kw.get("output_final_state"),
            "scan contract",
        )
        y, state = scan(q, k, v, g=g, beta=beta, **kw)
        check(
            state is None
            and q.shape == k.shape == (64, 64, 16, 128)
            and v.shape == y.shape == (64, 64, 32, 128)
            and g.shape == beta.shape == (64, 64, 32),
            "scan shape",
        )
        cache.update(q=q, k=k, v=v, g=g, beta=beta, kw=kw, core=y[:, -1, 5].clone())
        return y, state

    def norm(_, args):
        a, b = args
        check(a.reshape(64, 64, 32, 128)[:, -1, 5].equal(cache["core"]), "pre norm")
        cache["gate"] = b.reshape(64, 64, 32, 128)[:, -1, 5].clone()

    with (
        patch.object(owner, "torch_chunk_gated_delta_rule", record),
        op.norm.register_forward_pre_hook(norm),
    ):
        clean = g.st.forward(layer, t["b"][0], t["states"]["clean"])
    check(clean.roll(17, 0).cpu().equal(t["roll"]), "unmodified scan")
    return cache, scan


def compute(layer, t, u):
    c, scan = collect(layer, t)
    q, k, v, h, beta = (c[k] for k in ("q", "k", "v", "g", "beta"))
    for a in (q, k, v, h, beta):
        check(a[:, :55].equal(arrow.peer(a[:, :55])), "common prefix")
    q2 = swap_final(q)
    k2, h2, b2, v2 = map(arrow.peer, (k, h, beta, v))
    norm = layer.linear_attn.norm
    core, z = c["core"], c["gate"]
    x = t["heads"][:, 5]
    check(
        norm(core, z).equal(x)
        and norm(arrow.peer(core), arrow.peer(z)).equal(arrow.peer(x)),
        "isolated norm",
    )
    edits = {
        "native.clean": x,
        "native.swap": arrow.peer(x),
        "gate": norm(core, arrow.peer(z)),
    }

    def apply(mask, value):
        output, state = scan(
            q2 if mask & 1 else q,
            k2 if mask & 2 else k,
            value,
            g=h2 if mask & 2 else h,
            beta=b2 if mask & 2 else beta,
            **c["kw"],
        )
        check(state is None, "no cache")
        return output[:, -1, 5].clone()

    for i in range(1, 8):
        raw = apply(i, v2 if i & 4 else v)
        if i == 7:
            check(raw.equal(arrow.peer(core)), "peer reconstruction")
        edits[str(i)] = norm(raw, z)
    turns = {}
    for i in (None, *p.POSITIONS):
        if i is not None:
            for label, single in (("single", True), ("omit", False)):
                moved = select(v, i, single)
                edits[f"{i}.{label}"] = norm(apply(0, moved), z)
        index = slice(55, 64) if i is None else i
        a = v[:, index, 5]
        y = v2[:, index, 5]
        rotated = arrow.lattice.rotate(a, y)
        key = "turn" if i is None else str(i)
        for tag, alt in rotated.items():
            moved = v.clone()
            moved[:, index, 5] = alt
            edits[key + ("_" if i is None else ".") + tag] = norm(apply(0, moved), z)

        def take(value):
            return value.reshape(64, -1)

        turns[key] = arrow.gram(
            arrow.metrics(
                take(a), take(y), take(rotated["plus"]), take(rotated["minus"])
            )
        ).tolist()
    check(apply(0, v).equal(core) and set(edits) == set(p.ARMS), "native return")
    delta = {k: ((y.double() - x.double()) @ u).tolist() for k, y in edits.items()}
    return edits, {"turns": turns, "delta": delta}


def run(dest, packed, source, folder, job):
    axes = arrow.directions(p.ROOT)

    def operate(layer, slots):
        for t in slots:
            values, rec = compute(layer, t, axes[0].to(t["heads"].device))
            arrow.apply(layer, t, values, rec)

    base.execute(p, dest, packed, source, job, "deposit", 409, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
