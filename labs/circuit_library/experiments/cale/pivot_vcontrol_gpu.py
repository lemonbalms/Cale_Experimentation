"""Location and orientation controls at V with the original, induced and isolated reads."""

from functools import partial

import numpy as np
import torch

from experiments.cale import pivot_content_gpu as c
from experiments.cale import pivot_vcontrol as p
from experiments.cale.causal_stats import check

r, pack, I = c.r, c.pack, p.I
OPEN = [6, 15, 16, 17, 18, 19]
SOLO = [10, 26, 27, 28, 29, 30]
NATIVE = [20, 21, 22, 23, 24, 25, 31]
FIXED = [j for j in range(32) if j not in OPEN + SOLO + NATIVE]
PROBES = [19, 25, 30]


def boundary(h, e, i):
    if i < 24:
        r.previous.boundary(h, e, i, "vcontrol")
        return
    h[:16] = r.g.engine.anchor.mix(h[:16], i, e)
    z = pack(h)
    if i == 24:
        check(
            z[9, :, :-3].equal(z[8, :, :-3]) and z[9, :, -2:].equal(z[8, :, -2:]),
            "sender",
        )
        z[OPEN + SOLO] = z[9].clone().expand(len(OPEN + SOLO), -1, -1, -1)
        z[NATIVE] = z[0].clone().expand(len(NATIVE), -1, -1, -1)
    for rows, ref in ((OPEN + SOLO, 9), (NATIVE, 0)):
        check(
            z[rows, :, :-1].equal(z[ref, :, :-1].expand(len(rows), -1, -1, -1)),
            "history",
        )
    for row, ref in zip(PROBES, (9, 0, 8), strict=True):
        check(z[row, :, -1].equal(z[ref, :, -1]), "recovery")
    if i < 32:
        for rows, ref in ((OPEN, 9), (NATIVE, 0), (SOLO, 8)):
            check(
                z[rows, :, -1].equal(z[ref, :, -1].expand(len(rows), -1, -1)),
                "premature divergence",
            )


def hybrid(h):
    z = pack(h)
    x = z.clone()
    x[SOLO, :, -3:-1] = z[8, :, -3:-1]
    check(
        x[:, :, -1].equal(z[:, :, -1]) and x[:, :, :-3].equal(z[:, :, :-3]),
        "last input",
    )
    return x.flatten(0, 1)


def change(z, v, rows, base, target, repair):
    main, *controls, probe = rows
    site = -3
    v[main, :, site] = target
    v[probe, :, site] = target if not repair else base
    v[controls, :, site] = base
    dx = target.float() - base.float()
    norm = dx.norm(dim=-1)
    units = []
    for j, k in zip(controls[:2], (-4, -2), strict=True):
        v[j, :, k] = (z[j, :, k].float() + dx).to(z.dtype)
        length = (v[j, :, k].float() - z[j, :, k].float()).norm(dim=-1)
        units.append(
            torch.stack(
                (norm, length / norm.clamp_min(1e-25), torch.zeros_like(norm)), dim=-1
            )
        )
    rotated, geom = r.g.block.rotated(base[:, None], target[:, None])
    for j, a in zip(controls[2:], rotated[1:], strict=True):
        v[j, :, site] = a[:, 0]
    return torch.cat([torch.stack(units, 1), geom], dim=1)


def transform(y, start, repair):
    z = pack(y)
    check(0 < start < y.shape[-1], "value width")
    out = z.clone()
    a = z[:, :, :, start:]
    b = out[:, :, :, start:]
    first, pair, clean = a[8, :, -3], a[9, :, -3], a[0, :, -3]
    check(
        a[OPEN, :, :-1].equal(a[9, :, :-1].expand(len(OPEN), -1, -1, -1))
        and a[SOLO, :, :-1].equal(a[8, :, :-1].expand(len(SOLO), -1, -1, -1))
        and a[NATIVE, :, :-1].equal(a[0, :, :-1].expand(len(NATIVE), -1, -1, -1)),
        "projection input",
    )
    # Both control sets start at the same V. Other inputs differ in open vs solo.
    stats = []
    for rows in (OPEN, SOLO):
        stats.append(change(a, b, rows, first, pair, repair))
    b[6, :, -3] = first
    b[19, :, -3] = pair if repair else first
    stats.append(change(a, b, NATIVE[:6], clean, clean.flip(0), repair))
    b[31, :, -3] = ((clean.float() + clean.flip(0).float()) / 2).to(clean.dtype)
    check(
        out[:, :, :, :start].equal(z[:, :, :, :start])
        and b[:, :, :-4].equal(a[:, :, :-4])
        and b[:, :, -1].equal(a[:, :, -1])
        and b[FIXED].equal(a[FIXED]),
        "collateral read",
    )
    check(
        b[6, :, -3].equal(first)
        and b[10, :, -3].equal(pair)
        and b[20, :, -3].equal(clean.flip(0)),
        "signal",
    )
    if repair:
        check(b[PROBES].equal(a[PROBES]), "input repair")
    return out.flatten(0, 1), torch.stack(stats)


def projection(op, args, kwargs, x, repair):
    saved = []

    def edit(module, inputs, y):
        check(y.shape[-1] == 2 * op.key_dim + op.value_dim, "QKV layout")
        out, stats = transform(y, 2 * op.key_dim, repair)
        saved.append(stats)
        return out

    handle = op.in_proj_qkv.register_forward_hook(edit)
    try:
        result = c.first(op.forward(x, *args[1:], **kwargs))
    finally:
        handle.remove()
    check(len(saved) == 1, "value count")
    return pack(result), saved[0]


def calibrate(x):
    z = pack(x)[:, :, -3].double()
    d = z[9] - z[8]
    return torch.stack(((d[1] - d[0]) / 2, z[0, 0] - z[0, 1]))


def receive(layer, b, h, e, i, group, audit, *, sums):
    linear = layer.layer_type == "linear_attention"
    check(linear == (i % 4 != 3) and b["x"].shape[1] == e + 18, "module")
    mod = layer.linear_attn if linear else layer.self_attn
    calls = []
    seen = []

    def validate(module, args, indices):
        c.check_index(indices, e + 18)
        seen.append(i)

    def hook(op, args, kwargs, result):
        check(
            not calls
            and kwargs.get("cache") is None
            and kwargs.get("past_key_values") is None,
            "cache",
        )
        calls.append(i)
        raw = pack(c.first(result))
        x = hybrid(args[0])
        if i in p.LINEAR:
            d = calibrate(args[0])
            if i not in sums:
                sums[i] = torch.zeros_like(d)
            sums[i].add_(d)
            cut, s = projection(op, args, kwargs, x, False)
            y, geom = projection(op, args, kwargs, x, True)
            check(s.equal(geom) and y[FIXED].equal(raw[FIXED]), "control parity")
            keep = [k for k in range(32) if k not in PROBES]
            check(cut[keep].equal(y[keep]), "replay leak")
            check(y[PROBES].equal(y[[9, 0, 8]]), "restored module")
            damage = (cut[PROBES, :, -1].float() - y[PROBES, :, -1].float()).norm(
                dim=-1
            )
            audit.setdefault("targets", []).append(
                [i, damage.cpu().tolist(), geom.cpu().tolist()]
            )
        else:
            y = pack(c.first(op.forward(x, *args[1:], **kwargs)))
            check(
                y[FIXED + OPEN + NATIVE].equal(raw[FIXED + OPEN + NATIVE]),
                "unexpected bypass",
            )
        out = raw.clone()
        out[:, :, -1] = y[:, :, -1]
        check(out[:, :, :-1].equal(raw[:, :, :-1]), "sender changed")
        return (
            (out.flatten(0, 1), *result[1:])
            if isinstance(result, tuple)
            else out.flatten(0, 1)
        )

    guard = None if linear or i < 32 else mod.indexer.register_forward_hook(validate)
    handle = mod.register_forward_hook(hook, with_kwargs=True)
    try:
        out = r.previous.st.forward(layer, b, h)
        check(calls == [i], "missing read")
        audit["reads"].append(i)
        if guard is not None:
            check(seen == [i, i], "index count")
            audit.setdefault("index", []).append([i, e + 18, 2])
        return out
    finally:
        handle.remove()
        if guard is not None:
            guard.remove()


def run(dest, packed, source, folder, job):
    study = p.Study()
    sums = {}
    r.g.drive(
        dest,
        packed,
        source,
        job,
        study,
        study.key,
        r.g.schedule,
        r.send,
        boundary,
        reader=partial(receive, sums=sums),
    )
    check(tuple(sums) == p.LINEAR, "direction layers")
    with (folder / f"directions-{job}.npy").open("xb") as f:
        np.save(f, torch.stack(list(sums.values())).cpu().numpy(), allow_pickle=False)


if __name__ == "__main__":
    run(**vars(r.g.engine.base.cli().parse_args()))
