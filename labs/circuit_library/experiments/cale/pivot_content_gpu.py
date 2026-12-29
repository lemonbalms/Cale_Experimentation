"""Cross the value projection with the rest of the −3 read in the actual module."""

from functools import partial

import torch

from experiments.cale import pivot_content as plan
from experiments.cale import pivot_route_gpu as r
from experiments.cale.causal_stats import check

I, pack = r.I, r.pack
FIRST, PAIR = I["first"], I["1111"]
MIXED = {I[k]: PAIR if k[1] == "1" else FIRST for k in plan.p.CELLS if k[1] != k[2]}
PROBES = {row: FIRST if j % 2 == 0 else PAIR for j, (row, _) in enumerate(r.REF)}


def patch(y, start, changes):
    """At one position, substitute only projected V before convolution or head reshaping."""
    z = pack(y)
    check(z.ndim == 4 and 0 <= start < z.shape[-1], "value layout")
    v = z.clone()
    for row, source in changes.items():
        v[row, :, -3, start:] = z[source, :, -3, start:]
    check(
        v[:, :, :-3].equal(z[:, :, :-3])
        and v[:, :, -2:].equal(z[:, :, -2:])
        and v[:, :, -3, :start].equal(z[:, :, -3, :start]),
        "outside V",
    )
    return v.flatten(0, 1)


def first(result):
    return result[0] if isinstance(result, tuple) else result


def projected(op, args, kwargs, x, linear, changes):
    calls = []
    if linear:
        mod, start = op.in_proj_qkv, 2 * op.key_dim
        check(mod.out_features == start + op.value_dim, "packed QKV")
    else:
        mod, start = op.v_proj, 0

    def change(module, inputs, y):
        calls.append(1)
        return patch(y, start, changes)

    handle = mod.register_forward_hook(change)
    try:
        out = first(op.forward(x, *args[1:], **kwargs))
    finally:
        handle.remove()
    check(calls == [1], "missing or repeated value projection")
    return out


def probe(op, args, kwargs, raw, linear, i, audit):
    # All four checks have the open last input, at each of two early settings.
    z = pack(args[0])
    x = z.clone()
    for row, source in PROBES.items():
        if source == PAIR:
            x[row, :, -3] = z[FIRST, :, -3]
    check(x[:, :, -2:].equal(z[:, :, -2:]), "probe query or middle changed")
    v = pack(projected(op, args, kwargs, x.flatten(0, 1), linear, PROBES)).clone()
    damage = []
    for row, ref in r.REF:
        check(raw[row].equal(raw[ref]), "probe reference")
        damage.append((v[row, :, -1].float() - raw[ref, :, -1].float()).norm(dim=-1))
        v[row, :, -1] = raw[ref, :, -1]
    check(v[:, :, -1].equal(raw[:, :, -1]), "probe repair")
    audit.setdefault("projections", []).append([i, *torch.stack(damage).cpu().tolist()])


def check_index(indices, n):
    """Every final query must read the same complete unpadded set, once per key."""
    check(
        indices.ndim in (3, 4)
        and indices.shape[0] == 64
        and indices.shape[-2] == n
        and indices.shape[-1] >= n
        and indices.dtype in (torch.int32, torch.int64),
        "index layout",
    )
    rows = indices[..., -1, :]
    check(rows.numel() > 0 and not (rows == n).any(), "incomplete key set")
    ordered = rows.masked_fill(rows == -1, n).sort(-1).values
    target = torch.arange(
        rows.shape[-1], device=rows.device, dtype=rows.dtype
    ).clamp_max(n)
    check(ordered.equal(target.expand_as(ordered)), "incomplete key set")


def receive(layer, b, h, e, i, group, audit):
    if i < 32:
        return r.previous.receive(
            layer, b, h, e, i, group, audit, substitute=r.substitute, merge=r.merge
        )
    linear = layer.layer_type == "linear_attention"
    check(linear == (i % 4 != 3) and b["x"].shape[1] == e + 18, "module type")
    mod = layer.linear_attn if linear else layer.self_attn
    calls = []

    def hook(op, args, kwargs, out):
        check(
            not calls
            and kwargs.get("cache") is None
            and kwargs.get("past_key_values") is None,
            "reader cache",
        )
        calls.append(i)
        raw = first(out)
        inputs = r.substitute(args[0], 2)
        # Agreement with an ordinary rerun at the whole-row endpoints. The controls
        # and exact output repairs still use the same computation as the row test.
        whole = first(op.forward(inputs, *args[1:], **kwargs))
        mixed = projected(op, args, kwargs, inputs, linear, MIXED)
        kept = [n for n in range(32) if n not in MIXED]
        check(pack(mixed)[kept].equal(pack(whole)[kept]), "endpoint disagreement")
        v = pack(r.merge(raw, whole, 2, i, audit))
        for row in MIXED:
            v[row, :, -1] = pack(mixed)[row, :, -1]
        check(v[:, :, :-1].equal(pack(raw)[:, :, :-1]), "sender leak")
        probe(op, args, kwargs, pack(raw), linear, i, audit)
        final = v.flatten(0, 1)
        return (final, *out[1:]) if isinstance(out, tuple) else final

    seen = []
    n = b["x"].shape[1]

    def validate_index(module, args, indices):
        check_index(indices, n)
        seen.append(i)

    guard = None if linear else mod.indexer.register_forward_hook(validate_index)
    handle = mod.register_forward_hook(hook, with_kwargs=True)
    try:
        out = r.previous.st.forward(layer, b, h)
        check(calls == [i], "missing read")
        if not linear:
            check(seen == [i] * 4, "index count")
            audit.setdefault("index", []).append([i, n, len(seen)])
        return out
    finally:
        handle.remove()
        if guard is not None:
            guard.remove()


def run(dest, packed, source, folder, job):
    study = plan.Study()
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
