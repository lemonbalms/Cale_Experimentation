"""Use the original depthwise convolution and delta rule with isolated value inputs."""

import sys
from unittest.mock import patch

from experiments.cale import pivot_deposit_gpu as deposit
from experiments.cale import pivot_stencil as p
from experiments.cale.causal_stats import check

arrow, g, base = deposit.arrow, deposit.g, deposit.base


def swap(x, positions):
    idx = list(positions)
    out = x.clone()
    out[:, idx] = arrow.peer(x[:, idx])
    return out


def support(positions):
    return {j for i in positions for j in range(i, min(64, i + 4))}


def capture(layer, t):
    op = layer.linear_attn
    owner = sys.modules[type(op).__module__]
    fn = owner.causal_conv1d_forward
    context = {}

    def save(conv, x, cache, index, **kw):
        check(
            not context
            and cache is None
            and index == 38
            and conv is op.conv1d
            and conv.kernel_size == (4,)
            and conv.groups == conv.in_channels == conv.out_channels == 8192
            and x.shape == (64, 8192, 64)
            and op.key_dim == 2048,
            "four-tap contract",
        )
        context.update(full=x.clone(), index=index, kw=kw)
        return fn(conv, x, cache, index, **kw)

    with patch.object(owner, "causal_conv1d_forward", save):
        c, scan = deposit.collect(layer, t)
    head = slice(4096 + 5 * 128, 4096 + 6 * 128)
    pre = context["full"][:, head].transpose(1, 2).clone()
    post = c["v"][:, :, 5]
    check(
        pre[:, :55].equal(arrow.peer(pre[:, :55]))
        and post[:, :55].equal(arrow.peer(post[:, :55])),
        "prefix",
    )

    def conv(values):
        all_x = context["full"].clone()
        all_x[:, head] = values.transpose(1, 2)
        y = fn(op.conv1d, all_x, None, context["index"], **context["kw"])
        return y[:, head].transpose(1, 2).clone()

    def read(value):
        inp = c["v"].clone()
        inp[:, :, 5] = value
        y, state = scan(c["q"], c["k"], inp, g=c["g"], beta=c["beta"], **c["kw"])
        check(state is None, "scan cache")
        return op.norm(y[:, -1, 5], c["gate"])

    x = t["heads"][:, 5]
    check(
        conv(pre).equal(post) and conv(swap(pre, p.ALL)).equal(arrow.peer(post)),
        "native and peer filter",
    )
    check(read(post).equal(x), "native path")
    return pre, post, conv, read


def controls(x, positions):
    idx = list(positions)
    a = x[:, idx]
    b = arrow.peer(a)
    turns = arrow.lattice.rotate(a, b)

    def take(v):
        return v.flatten(1)

    gram = arrow.gram(arrow.metrics(*map(take, (a, b, turns["plus"], turns["minus"]))))
    out = {}
    for name, change in turns.items():
        out[name] = x.clone()
        out[name][:, idx] = change
    return out, gram.tolist()


def record(edits, turns, x, u):
    delta = {k: ((y.double() - x.double()) @ u).tolist() for k, y in edits.items()}
    return edits, {"turns": turns, "delta": delta}


def compute(layer, t, u):
    pre, post, conv, read = capture(layer, t)
    x = t["heads"][:, 5]
    edits = {
        "native.clean": x,
        "native.swap": arrow.peer(x),
        "all": read(arrow.peer(post)),
    }
    turns = {}
    for tag in p.CONTROLS:
        before = tag.startswith("pre.")
        value = pre if before else post

        def run(changed, at_pre=before):
            return read(conv(changed) if at_pre else changed)

        positions = p.BLOCKS.get(tag, p.ALL)
        variants, turns[tag] = controls(value, positions)
        for sense, change in variants.items():
            edits[tag + "." + sense] = run(change)
        if tag in p.BLOCKS:
            one = swap(value, positions)
            other = swap(arrow.peer(value), positions)
            check(arrow.peer(one).equal(other), "complement")
            if before:
                still = sorted(set(range(64)) - support(positions))
                filtered = conv(one)
                check(filtered[:, still].equal(post[:, still]), "causal isolation")
                edits[tag + ".only"] = read(filtered)
            else:
                edits[tag + ".only"] = read(one)
            edits[tag + ".omit"] = run(other)
    restored = swap(swap(pre, p.ALL), p.ALL)
    check(
        restored.equal(pre)
        and read(conv(restored)).equal(x)
        and set(edits) == set(p.ARMS),
        "return path",
    )
    return record(edits, turns, x, u)


def run(dest, packed, source, folder, job):
    axes = arrow.directions(p.ROOT)

    def operate(layer, slots):
        for t in slots:
            values, rec = compute(layer, t, axes[0].to(t["heads"].device))
            arrow.apply(layer, t, values, rec)

    base.execute(p, dest, packed, source, job, "stencil", 410, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
