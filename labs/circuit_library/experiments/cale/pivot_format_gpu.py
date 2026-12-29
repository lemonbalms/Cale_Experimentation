"""Alter the boundary tokens while keeping each set of 8 interventions in its own format."""

from functools import partial

from experiments.cale import lab_stream as st
from experiments.cale import pivot_format as p
from experiments.cale import pivot_pair_gpu as g
from experiments.cale.causal_stats import check


def schedule(seq):
    return [u for pair in seq for u in pair * 8]


def pack(h):
    return h.unflatten(0, (4, 8, 2))


def boundary(h, e, i):
    z = pack(h)
    if i <= 15:
        check(z.equal(z[:, :1].expand_as(z)), "within format")
    if i == 15:
        z[:, 1:, :, e - 8 : e] = z[:, :1, :, e - 8 : e].flip(2)
    if i == 19:
        z[:, 2:, :, :e] = z[:, :1, :, :e]
    if i == 27:
        z[:, 1, :, :e] = z[:, 0, :, :e]
    if i < 24:
        check(z[:, 3:].equal(z[:, 2:3].expand_as(z[:, 3:])), "early")
    if 15 <= i < 19:
        check(z[:, 1].equal(z[:, 2]), "donor parity")


def combine(z, ref, key):
    base = z[:, 2]
    check(z[:, 3:].equal(base[:, None].expand_as(z[:, 3:])), "recipient parity")
    z[:, 3] = ref
    for j, c in enumerate(p.LAYOUTS):
        for i, pos in enumerate(p.sites(key, c).values(), 4):
            k = list(pos)
            z[j, i][:, k] = ref[j][:, k]
    edits = z[:, 4:].float() - base[:, None].float()
    delta = ref.float() - base.float()
    if key == "fixed":
        check(
            (edits[:, 0] + edits[:, 1]).equal(edits[:, 2])
            and (edits[:, 2] + edits[:, 3]).equal(delta),
            "factor reconstruction",
        )
    else:
        check(
            (edits[:, 0] + edits[:, 1]).equal(edits[:, 2] + edits[:, 3]),
            "order reconstruction",
        )
        check(
            (edits[:, 0] + edits[:, 1]).equal(
                delta * delta.new_tensor([0, 1, 1, 0, 0, 1, 1, 0, 0])[:, None]
            ),
            "paired slots",
        )
    return edits.square().sum((-1, -2)).sqrt().cpu().tolist()


def step(layer, b, h, e, checks, key):
    mod = layer.linear_attn
    proj = mod.out_proj
    saved = []

    def capture(module, args):
        check(len(args) == 1 and len(saved) < 2, "projection count")
        if not saved:
            saved.append(args[0])
            return None
        v = pack(saved[0]).clone()
        ref = pack(args[0])[:, 3, :, e + 11 :, g.block.SL]
        checks.append(combine(v[:, :, :, e + 11 :, g.block.SL], ref, key))
        saved.append(None)
        return (v.flatten(0, 2),)

    def modify(module, args, kw, raw):
        check(
            len(saved) == 1 and kw.get("cache") is None and proj.bias is None,
            "attention",
        )
        z = pack(args[0]).clone()
        z[:, 3, :, e - 8 : e] = z[:, 1, :, e - 8 : e]
        alt = module.forward(z.flatten(0, 2), *args[1:], **kw)
        check(
            len(saved) == 2
            and pack(raw)[:, :3].equal(pack(alt)[:, :3])
            and raw[:, : e + 11].equal(alt[:, : e + 11]),
            "source",
        )
        return alt

    pre = proj.register_forward_pre_hook(capture)
    hook = mod.register_forward_hook(modify, with_kwargs=True)
    try:
        out = st.forward(layer, b, h)
        check(len(saved) == 2, "hook count")
        return out
    finally:
        pre.remove()
        hook.remove()


def run(dest, packed, source, folder, job, key):
    g.drive(
        dest,
        packed,
        source,
        job,
        p.Study(key),
        key,
        schedule,
        partial(step, key=key),
        boundary,
    )


if __name__ == "__main__":
    cli = g.engine.base.cli()
    cli.add_argument("key", choices=p.GROUPS)
    run(**vars(cli.parse_args()))
