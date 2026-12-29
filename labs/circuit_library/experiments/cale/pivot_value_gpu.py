"""Hold -3 V fixed outside one reader class or one convolution destination."""

import sys
from functools import partial
from unittest.mock import patch

import torch

from experiments.cale import pivot_content_gpu as c
from experiments.cale import pivot_value as p
from experiments.cale.causal_stats import check

r, pack = c.r, c.pack
CELLS = {r.I[tag]: tuple(map(int, tag)) for tag in p.p.CELLS}
CLOSED = {row: c.PAIR if bits[0] == 0 else c.FIRST for row, bits in CELLS.items()}
for row, ref in r.REF:
    CLOSED[row] = CLOSED[ref]


def flips(linear, repair):
    """Rows using the opposite input to the same convolution for each destination."""
    cols = (2, 3) if linear else (1,)
    values = []
    for col in cols:
        choices = [k for k, b in CELLS.items() if b[0] != b[col]]
        for j, (row, ref) in enumerate(r.REF):
            cut = not repair and (not linear or j % 2 == col - 2)
            if CELLS[ref][0] != int(not cut):
                choices.append(row)
        values.append(choices)
    return values


def assemble(native, flipped, start, repair):
    """Both tensors are B x channels x time, with post-activation values."""
    check(
        native.shape == flipped.shape
        and native.ndim == 3
        and 0 < start < native.shape[1],
        "filter layout",
    )
    check(
        native[:, :start].equal(flipped[:, :start])
        and native[:, :, :-3].equal(flipped[:, :, :-3]),
        "non-value convolution leak",
    )
    full, other = pack(native), pack(flipped)
    out = full.clone()
    history, now = flips(True, repair)
    out[history, :, start:, -3:-1] = other[history, :, start:, -3:-1]
    out[now, :, start:, -1] = other[now, :, start:, -1]
    check(
        out[:, :, :start].equal(full[:, :, :start])
        and out[:, :, :, :-3].equal(full[:, :, :, :-3]),
        "mix leak",
    )
    return out.flatten(0, 1)


def filtered(op, args, kwargs, x, repair):
    owner = sys.modules[type(op).__module__]
    original = owner.causal_conv1d_forward
    start = 2 * op.key_dim
    seen = []

    def select(conv, y, *a, **kw):
        check(
            conv is op.conv1d
            and not seen
            and a[0] is None
            and y.shape[1] == start + op.value_dim,
            "filter call",
        )
        seen.append(1)
        changed = c.patch(y.transpose(1, 2), start, CLOSED).transpose(1, 2)
        native = original(conv, y, *a, **kw)
        other = original(conv, changed, *a, **kw)
        return assemble(native, other, start, repair)

    with patch.object(owner, "causal_conv1d_forward", select):
        result = c.first(op.forward(x, *args[1:], **kwargs))
    check(seen == [1], "missing filter")
    return result


def indexed(op, args, kwargs, x, repair):
    (rows,) = flips(False, repair)
    return c.projected(op, args, kwargs, x, False, {j: CLOSED[j] for j in rows})


def merge(raw, whole, cut, restored, i, audit):
    native, ordinary, closed, opened = map(pack, (raw, whole, cut, restored))
    check(
        native[list(r.FIXED)].equal(ordinary[list(r.FIXED)])
        and ordinary[list(r.FIXED)].equal(closed[list(r.FIXED)]),
        "changed controls",
    )
    keep = [*r.FIXED, *CELLS]
    check(closed[keep].equal(opened[keep]), "repair crossed branches")
    # Equal -3 V and background settings must match unmodified module reruns.
    active = (1,) if i % 4 == 3 else (2, 3)
    endpoints = [k for k, b in CELLS.items() if all(b[j] == b[0] for j in active)]
    check(ordinary[endpoints].equal(opened[endpoints]), "ordinary endpoint drift")
    check(native[c.PAIR].equal(opened[c.PAIR]), "full read drift")
    damage = []
    for row, ref in r.REF:
        check(
            native[row].equal(native[ref]) and opened[row].equal(opened[ref]),
            "V reassembly",
        )
        damage.append(
            (closed[row, :, -1].float() - opened[row, :, -1].float()).norm(dim=-1)
        )
    audit["reads"].append([i, *torch.stack(damage).cpu().tolist()])
    out = native.clone()
    out[list(r.ROWS), :, -1] = opened[list(r.ROWS), :, -1]
    check(out[:, :, :-1].equal(native[:, :, :-1]), "sender changed")
    return out.flatten(0, 1)


def receive(layer, b, h, e, i, group, audit):
    if i < 32:
        return r.previous.receive(
            layer, b, h, e, i, group, audit, substitute=r.substitute, merge=r.merge
        )
    linear = layer.layer_type == "linear_attention"
    check(
        linear == (group == 2) == (i % 4 != 3) and b["x"].shape[1] == e + 18,
        "reader type",
    )
    mod = layer.linear_attn if linear else layer.self_attn
    calls = []
    seen = []

    def hook(op, args, kwargs, result):
        check(
            not calls
            and kwargs.get("cache") is None
            and kwargs.get("past_key_values") is None,
            "reader cache",
        )
        calls.append(i)
        x = r.substitute(args[0], 0)
        ordinary = c.first(op.forward(x, *args[1:], **kwargs))
        fn = filtered if linear else indexed
        cut = fn(op, args, kwargs, x, False)
        repaired = fn(op, args, kwargs, x, True)
        final = merge(c.first(result), ordinary, cut, repaired, i, audit)
        return (final, *result[1:]) if isinstance(result, tuple) else final

    def validate_index(module, args, indices):
        c.check_index(indices, e + 18)
        seen.append(i)

    guard = None if linear else mod.indexer.register_forward_hook(validate_index)
    handle = mod.register_forward_hook(hook, with_kwargs=True)
    try:
        out = r.previous.st.forward(layer, b, h)
        check(calls == [i], "missing read")
        if not linear:
            check(seen == [i] * 4, "index count")
            audit.setdefault("index", []).append([i, e + 18, len(seen)])
        return out
    finally:
        handle.remove()
        if guard is not None:
            guard.remove()


def run(dest, packed, source, folder, job):
    study = p.Study()
    r.g.drive(
        dest,
        packed,
        source,
        job,
        study,
        study.key,
        r.g.schedule,
        r.send,
        partial(r.boundary, study=study),
        reader=receive,
    )


if __name__ == "__main__":
    run(**vars(r.g.engine.base.cli().parse_args()))
