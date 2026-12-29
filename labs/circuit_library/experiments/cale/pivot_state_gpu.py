"""Pass selected post-activation writes through the real gated delta module."""

import sys
from functools import partial
from unittest.mock import patch

import torch

from experiments.cale import pivot_content_gpu as c
from experiments.cale import pivot_state as p
from experiments.cale.causal_stats import check

r, pack, I = c.r, c.pack, p.I
FIRST, PAIR = I["first"], I["pair"]
VARIABLE = [j for j in range(32) if j not in p.FIXED]
SOURCES = [
    [j for j, tag in enumerate(p.ARMS) if tag.startswith(o + ".")] for o in p.ORIGINS
]
PROBES = [I[tag] for tag in p.REPAIRS]
TARGETS = [I[tag] for tag, _ in p.REPAIRS.values()]


def boundary(h, e, i, *, groups):
    if i < 24:
        r.previous.boundary(h, e, i, "state")
        return
    h[:16] = r.g.engine.anchor.mix(h[:16], i, e)
    z = pack(h)
    if i == 24:
        check(
            z[PAIR, :, :-3].equal(z[FIRST, :, :-3])
            and z[PAIR, :, -2:].equal(z[FIRST, :, -2:]),
            "sender",
        )
    for rows, ref in groups:
        if i == 24:
            z[rows] = z[ref].clone().expand(len(rows), -1, -1, -1)
        seq = slice(None) if i < 32 else slice(-1)
        check(
            z[rows, :, seq].equal(z[ref, :, seq].expand(len(rows), -1, -1, -1)),
            "history drift",
        )


def perturb(y, start):
    z = pack(y)
    check(0 < start < y.shape[1] and y.shape[2] >= 4, "channels")
    check(
        z[VARIABLE, :, :, :-1].equal(
            z[FIRST, :, :, :-1].expand(len(VARIABLE), -1, -1, -1)
        ),
        "prehistory",
    )
    a = z[FIRST, :, start:]
    delta = z[PAIR, :, start:, -3].float() - a[:, :, -3].float()
    out = z.clone()
    out[SOURCES[0], :, start:, -3] = z[PAIR, :, start:, -3]
    shift = (a[:, :, -4].float() + delta).to(y.dtype)
    out[SOURCES[1], :, start:, -4] = shift
    check(
        out[:, :, :start].equal(z[:, :, :start])
        and out[:, :, :, :-4].equal(z[:, :, :, :-4])
        and out[:, :, :, -2:].equal(z[:, :, :, -2:]),
        "unintended input",
    )
    actual = shift.float() - a[:, :, -4].float()
    n = delta.norm(dim=-1)
    return out.flatten(0, 1), torch.stack(
        (n, actual.norm(dim=-1) / n.clamp_min(1e-25)), dim=-1
    )


def select(native, alt, start, restore):
    a, d = pack(native), pack(alt)
    check(
        a[:, :, :start].equal(d[:, :, :start])
        and a[:, :, :, :-4].equal(d[:, :, :, :-4])
        and a[SOURCES[0], :, :, -4].equal(d[SOURCES[0], :, :, -4]),
        "filter leak",
    )
    out = a.clone()
    for k, sites in enumerate(p.SITES):
        rows = [I[tag] for tag in p.CELLS if tag.split(".")[1][k] == "1"]
        rows += [I[tag] for tag, (_, cut) in p.REPAIRS.items() if restore or cut != k]
        for site in sites:
            out[rows, :, start:, site] = d[rows, :, start:, site]
    full = [I[o + ".111"] for o in p.ORIGINS]
    check(out[full].equal(d[full]) and out[I["zero"]].equal(a[I["zero"]]), "endpoints")
    if restore:
        check(out[PROBES].equal(out[TARGETS]), "write repair")
    changes = d[full, :, start:, -3:-1].float() - a[full, :, start:, -3:-1].float()
    norms = changes.norm(dim=2)
    cos = (changes[0] * changes[1]).sum(1) / (norms[0] * norms[1]).clamp_min(1e-25)
    return out.flatten(0, 1), torch.stack((*norms, cos), dim=-1)


def filtered(op, args, kwargs, restore):
    owner = sys.modules[type(op).__module__]
    original = owner.causal_conv1d_forward
    start = 2 * op.key_dim
    seen = []

    def conv(module, y, *a, **kw):
        check(
            not seen
            and a[0] is None
            and op.conv1d is module
            and y.shape[1] == start + op.value_dim,
            "unexpected filter",
        )
        modified, ratio = perturb(y, start)
        native = original(module, y, *a, **kw)
        alt = original(module, modified, *a, **kw)
        out, stats = select(native, alt, start, restore)
        seen.append((ratio, stats))
        return out

    with patch.object(owner, "causal_conv1d_forward", conv):
        result = pack(c.first(op.forward(*args, **kwargs)))
    check(len(seen) == 1, "filter coverage")
    return result, seen[0]


def receive(
    layer,
    b,
    h,
    e,
    i,
    group,
    audit,
    *,
    evaluate=filtered,
    probes=PROBES,
    targets=TARGETS,
):
    check(
        i in p.LINEAR
        and layer.layer_type == "linear_attention"
        and b["x"].shape[1] == e + 18,
        "reader site",
    )
    calls = []

    def hook(op, args, kwargs, result):
        check(
            not calls and kwargs.get("cache") is None and op.conv_kernel_size == 4,
            "cache or kernel",
        )
        calls.append(i)
        raw = pack(c.first(result))
        cut, stats = evaluate(op, args, kwargs, False)
        changed, again = evaluate(op, args, kwargs, True)
        check(
            len(stats) == len(again)
            and all(u.equal(v) for u, v in zip(stats, again, strict=True)),
            "unstable measurement",
        )
        keep = [j for j in range(32) if j not in probes]
        check(
            changed[keep].equal(cut[keep])
            and changed[list(p.FIXED)].equal(raw[list(p.FIXED)]),
            "control changed",
        )
        check(changed[probes].equal(changed[targets]), "module restoration")
        damage = (cut[probes, :, -1].float() - changed[probes, :, -1].float()).norm(
            dim=-1
        )
        audit["reads"].append(
            [i, damage.cpu().tolist(), *(v.cpu().tolist() for v in stats)]
        )
        out = raw.clone()
        out[VARIABLE, :, -1] = changed[VARIABLE, :, -1]
        check(out[:, :, :-1].equal(raw[:, :, :-1]), "nonfinal edits")
        return (
            (out.flatten(0, 1), *result[1:])
            if isinstance(result, tuple)
            else out.flatten(0, 1)
        )

    handle = layer.linear_attn.register_forward_hook(hook, with_kwargs=True)
    try:
        out = r.previous.st.forward(layer, b, h)
        check(calls == [i], "missing read")
        return out
    finally:
        handle.remove()


def run(dest, packed, source, folder, job):
    s = p.Study()
    r.g.drive(
        dest,
        packed,
        source,
        job,
        s,
        s.key,
        r.g.schedule,
        r.send,
        partial(boundary, groups=[(VARIABLE, FIRST)]),
        reader=receive,
    )


if __name__ == "__main__":
    run(**vars(r.g.engine.base.cli().parse_args()))
