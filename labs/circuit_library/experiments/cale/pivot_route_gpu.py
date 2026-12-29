"""Patch two preceding positions independently, retaining the final query and all sender states."""

from functools import partial

import torch

from experiments.cale import pivot_last_gpu as previous
from experiments.cale import pivot_route as p
from experiments.cale.causal_stats import check

g, pack, I = previous.g, previous.pack, p.I
ROWS = (6, 9, 10, *range(15, 32))
BLOCKS = tuple({I[name]: sites for name, sites in p.masks(n).items()} for n in range(3))
REF = tuple((I[r], I[name]) for r, (name, _) in p.REPAIRS.items())
FIXED = (0, 1, 2, 3, 4, 5, 7, 8, 11, 12, 13, 14)


def substitute(h, group):
    z = pack(h)
    v = z.clone()
    for row, sites in BLOCKS[group].items():
        for site in sites:
            v[row, :, site] = z[I["first"], :, site]
    check(
        v[:, :, -1].equal(z[:, :, -1]) and v[:, :, :-3].equal(z[:, :, :-3]),
        "query isolation",
    )
    return v.flatten(0, 1)


def merge(original, rerun, group, layer, audit):
    raw, cut = pack(original), pack(rerun)
    v = raw.clone()
    check(raw[list(FIXED)].equal(cut[list(FIXED)]), "control contamination")
    for j in BLOCKS[group]:
        v[j, :, -1] = cut[j, :, -1]
    if group:
        damage = []
        for r, ref in REF:
            check(raw[r].equal(raw[ref]), "pre-repair parity")
            damage.append((v[r, :, -1].float() - raw[ref, :, -1].float()).norm(dim=-1))
            v[r, :, -1] = raw[ref, :, -1]
            check(v[r].equal(raw[r]), "output repair")
        audit["reads"].append([layer, *torch.stack(damage).cpu().tolist()])
    else:
        audit["early"].append(layer)
    check(v[:, :, :-1].equal(raw[:, :, :-1]), "only final attention")
    return v.flatten(0, 1)


def send(layer, b, h, e, audits):
    out = previous.send(layer, b, h, e, audits)
    audits[-1]["early"] = []
    return out


def equivalences(study, i):
    # Two branches must coincide until the first reader where their settings diverge.
    seen = {study.steps[k] for k in range(25, i + 1)}
    if i >= 32 and getattr(study, "simultaneous", False):
        seen.update((1, 2))
    ids = {}
    out = []
    for name in p.CELLS:
        key = tuple(name[b] for b in (0, 1, 2, 3) if b in seen or (b == 3 and i >= 32))
        out.append(ids.setdefault(key, I[name]))
    return out


def boundary(h, e, i, study):
    if i < 24:
        previous.boundary(h, e, i, study.key)
        return
    z = pack(h)
    # The previous post23 arm is scratch after 23. post27 is still an anchor.
    h[:16] = g.engine.anchor.mix(h[:16], i, e)
    first, pair = z[I["first"]], z[I["1111"]]
    if i == 24:
        check(
            pair[:, :-3].equal(first[:, :-3]) and pair[:, -2:].equal(first[:, -2:]),
            "sender changed extra rows",
        )
        # Start all reader interventions after the 24th layer computation.
        z[list(ROWS)] = pair.clone().unsqueeze(0).expand(len(ROWS), -1, -1, -1)
        check(
            z[list(ROWS)].equal(pair.expand(len(ROWS), -1, -1, -1)), "identical start"
        )
    check(pair[:, :-3].equal(first[:, :-3]), "backward contamination")
    check(
        z[list(ROWS), :, :-1].equal(pair[None, :, :-1].expand(len(ROWS), -1, -1, -1)),
        "sender history",
    )
    check(z[I["0000"], :, -1].equal(first[:, -1]), "leak into final state")
    check(
        z[[I[k] for k in p.CELLS], :, -1].equal(z[equivalences(study, i), :, -1]),
        "early divergence",
    )
    for r, ref in REF:
        check(z[r].equal(z[ref]), "repaired state drift")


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
        partial(boundary, study=study),
        reader=partial(previous.receive, substitute=substitute, merge=merge),
    )


if __name__ == "__main__":
    cli = g.engine.base.cli()
    cli.add_argument("key", choices=p.GROUPS)
    run(**vars(cli.parse_args()))
