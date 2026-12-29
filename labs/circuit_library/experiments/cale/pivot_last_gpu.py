"""Recompute attention with specific earlier rows closed to the final query only."""

from functools import partial

import torch

from experiments.cale import lab_stream as st
from experiments.cale import pivot_last as p
from experiments.cale import pivot_pair_gpu as g
from experiments.cale.causal_stats import check

I = p.I
pack = g.engine.pack
SL = g.block.SL
A, B = -6, -3


def source(z, alt):
    """Retain the first change while adding or withholding the second one."""
    first, pair = I["first"], I["pair"]
    check(
        z[8:29].equal(z[5].expand_as(z[8:29])) and z[29:].equal(z[0].expand_as(z[29:])),
        "source inputs",
    )
    z[8:29, :, A, SL] = alt[:, A, SL]
    z[I["second"], :, A, SL] = z[5, :, A, SL]
    z[pair : I["second"] + 1, :, B, SL] = alt[:, B, SL]
    z[15:29, :, B, SL] = alt[:, B, SL]
    for j, site in enumerate((B, B - 1, B + 1), 29):
        z[j, :, site, SL] = z[0, :, site, SL].flip(0)
    check(
        z[first, :, :B].equal(z[pair, :, :B])
        and z[first, :, B + 1 :].equal(z[pair, :, B + 1 :]),
        "changed rows",
    )


def controls(z):
    first, pair = z[I["first"]], z[I["pair"]]
    base, edited = first[:, B : B + 1], pair[:, B : B + 1]
    values, geometry = g.block.rotated(base, edited)
    delta = edited.float() - base.float()
    norm = geometry[:, 0, 0]
    extra = []
    for j, site in enumerate((B - 1, B + 1), I["prev"]):
        check(z[j].equal(first), "displacement input")
        z[j, :, site] = (first[:, site].float() + delta[:, 0]).to(z.dtype)
        moved = z[j, :, site].float() - first[:, site].float()
        ratio = moved.norm(dim=-1) / norm.clamp_min(1e-25)
        extra.append(torch.stack((norm, ratio, torch.zeros_like(norm)), dim=-1))
    for j, signal in enumerate(values[1:], I["plus"]):
        check(z[j].equal(first), "turn input")
        z[j, :, B : B + 1] = signal
    return torch.cat((geometry, torch.stack(extra, dim=1)), dim=1).cpu().tolist()


def send(layer, b, h, e, checks):
    mod = layer.linear_attn
    saved = []

    def capture(module, args):
        check(len(args) == 1 and len(saved) < 2, "projection count")
        if not saved:
            saved.append(args[0])
            return None
        z = pack(saved[0]).clone()
        source(z, pack(args[0])[I["pair"]])
        saved.append(None)
        return (z.flatten(0, 1),)

    def hook(module, args, kw, raw):
        check(
            len(saved) == 1 and kw.get("cache") is None and mod.out_proj.bias is None,
            "sender",
        )
        x = pack(args[0]).clone()
        x[I["pair"], :, e - 8 : e] = x[1, :, e - 8 : e]
        y = module.forward(x.flatten(0, 1), *args[1:], **kw)
        check(
            len(saved) == 2 and y[:16].equal(raw[:16]) and y[:, :-6].equal(raw[:, :-6]),
            "sender contamination",
        )
        z = pack(y).clone()
        checks.append({"geometry": controls(z), "reads": []})
        return z.flatten(0, 1)

    pre = mod.out_proj.register_forward_pre_hook(capture)
    handle = mod.register_forward_hook(hook, with_kwargs=True)
    try:
        out = st.forward(layer, b, h)
        check(len(saved) == 2, "sender hooks")
        return out
    finally:
        handle.remove()
        pre.remove()


def hybrid(h, group):
    z = pack(h)
    v = z.clone()
    for tag, closed in p.masks(group).items():
        v[I[tag], :, list(closed)] = z[I["first"], :, list(closed)]
    check(
        v[:, :, -1].equal(z[:, :, -1]) and v[:, :, :B].equal(z[:, :, :B]),
        "query or prefix changed",
    )
    return v.flatten(0, 1)


def readout(original, rerun, group, layer, audit):
    raw, blocked = pack(original), pack(rerun)
    v = raw.clone()
    check(
        raw[:16].equal(blocked[:16]) and raw[29:].equal(blocked[29:]), "reference rerun"
    )
    repair = I[p.REPAIRS[group]]
    for tag in p.masks(group):
        v[I[tag], :, -1] = blocked[I[tag], :, -1]
    check(raw[repair].equal(raw[I["111"]]), "intact rescue control")
    damage = (v[repair, :, -1].float() - raw[repair, :, -1].float()).norm(dim=-1)
    v[repair, :, -1] = raw[I["111"], :, -1]
    check(
        v[repair].equal(raw[repair]) and v[:, :, :-1].equal(raw[:, :, :-1]),
        "wrong repair",
    )
    gaps = (v[I["111"], :, -1].float() - v[I["000"], :, -1].float()).norm(dim=-1)
    audit["reads"].append([layer, damage.cpu().tolist(), gaps.cpu().tolist()])
    return v.flatten(0, 1)


def receive(layer, b, h, e, i, group, audit, *, substitute=hybrid, merge=readout):
    linear = layer.layer_type == "linear_attention"
    check(linear == (i % 4 != 3) and b["x"].shape[1] == e + 18, "reader type")
    mod = layer.linear_attn if linear else layer.self_attn
    calls = []

    def hook(module, args, kwargs, raw):
        check(
            not calls
            and kwargs.get("cache") is None
            and kwargs.get("past_key_values") is None,
            "reader cache",
        )
        calls.append(i)
        alt = module.forward(substitute(args[0], group), *args[1:], **kwargs)
        if isinstance(raw, tuple):
            return (merge(raw[0], alt[0], group, i, audit), *raw[1:])
        return merge(raw, alt, group, i, audit)

    handle = mod.register_forward_hook(hook, with_kwargs=True)
    try:
        out = st.forward(layer, b, h)
        check(calls == [i], "missing reader")
        return out
    finally:
        handle.remove()


def boundary(h, e, i, key):
    z = pack(h)
    if i <= 15:
        check(z.equal(z[0].expand_as(z)), "input parity")
    h[:16] = g.engine.anchor.mix(h[:16], i, e)
    if i == 15:
        z[8:29] = z[1, None]
    if i == 19:
        z[8:29, :, :e] = z[0, None, :, :e]
    if i < 24:
        check(
            z[8:29].equal(z[5].expand_as(z[8:29]))
            and z[29:].equal(z[0].expand_as(z[29:])),
            "background",
        )
        return
    # Only -3 can differ at 24. In later layers -2 can carry an indirect effect.
    first, pair = z[I["first"]], z[I["pair"]]
    if i == 24:
        check(
            z[15:29].equal(pair.expand_as(z[15:29]))
            and pair[:, B + 1 :].equal(first[:, B + 1 :]),
            "sender isolation",
        )
    if i <= 27 or key == "windows":
        check(
            pair[:, :B].equal(first[:, :B])
            and z[16:29, :, :-1].equal(pair[None, :, :-1].expand_as(z[16:29, :, :-1])),
            "prefix isolation",
        )
        check(
            z[I["000"], :, -1].equal(first[:, -1]) and z[I["111"]].equal(pair),
            "final isolation",
        )
    if i == 27:
        z[I["late"], :, -1] = first[:, -1]
        if key == "last":
            z[16:29, :, :-1] = first[None, :, :-1]
    if i >= 27 and key == "windows":
        check(z[I["late"]].equal(z[I["011"]]), "late equivalence")
    check(z[24:27].equal(z[23, None].expand_as(z[24:27])), "repaired states")


def run(dest, packed, source, folder, job, key):
    study = p.Study(key)
    g.drive(
        dest,
        packed,
        source,
        job,
        study,
        key,
        g.schedule,
        send,
        partial(boundary, key=key),
        reader=receive,
    )


if __name__ == "__main__":
    cli = g.engine.base.cli()
    cli.add_argument("key", choices=p.GROUPS)
    run(**vars(cli.parse_args()))
