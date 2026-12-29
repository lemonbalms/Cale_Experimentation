"""Keep a paired native donor and compare free propagation with last-only changes."""

from functools import partial

import torch

from experiments.cale import pivot_fork as p
from experiments.cale import pivot_splice_gpu as edge
from experiments.cale import preflight
from experiments.cale.causal_stats import check

pack = edge.pack
r = edge.r
LAST = [p.I[k] for k in p.ARMS if k.startswith("last.")]
REPAIRED = [p.I[k] for k, _ in p.REPLAYS]
CELLS = [(mode, site) for mode in p.MODE for site in p.SITES]


def variants(y, start):
    z = pack(y)
    alt = z.clone()
    donor = z[0, :, start:, -3].flip(0)
    alt[:, :, start:, -3] = donor
    diff = alt[:, :, start:, -3].float() - z[:, :, start:, -3].float()
    moved = z.clone()
    moved[:, :, start:, -4] = (z[:, :, start:, -4].float() + diff).to(y.dtype)
    zero = z.clone()
    zero[:, :, start:, -3] = 0
    for obj, pos in ((alt, -3), (moved, -4), (zero, -3)):
        check(
            obj[:, :, :start].equal(z[:, :, :start])
            and obj[..., :pos].equal(z[..., :pos])
            and obj[..., pos + 1 :].equal(z[..., pos + 1 :]),
            "outside proposed input",
        )
    return tuple(v.flatten(0, 1) for v in (alt, moved, zero))


def apply(op, kernels, start, y, run):
    def read(mod, x):
        return pack(run(mod, x))

    raw = read(op, y)
    restored = read(kernels["restore"], y)
    check(restored.equal(raw), "kernel restoration")
    donor, translated, zeroed = (read(op, x) for x in variants(y, start))
    check(
        all(
            k[:, :, :start].equal(raw[:, :, :start])
            and k[..., :-4].equal(raw[..., :-4])
            for k in (donor, translated, zeroed)
        ),
        "leak",
    )
    cut = []
    for lag, pos in enumerate((-3, -2)):
        values = read(kernels["lag" + str(lag)], y)[..., pos]
        check(values.equal(zeroed[..., pos]), "wrong temporal path")
        cut.append(values)
    out = raw.clone()
    out[p.I["full"]] = donor[p.I["full"]]
    damage, geometry = [], []
    for mode, site in CELLS:
        swap, remove, move, rot, repair = [p.I[f"{mode}.{site}.{op}"] for op in p.OP]
        positions = p.SITES[site]
        for pos in positions:
            out[swap, :, :, pos] = donor[swap, :, :, pos]
            out[remove, :, :, pos] = cut[pos + 3][remove]
            out[repair, :, :, pos] = donor[repair, :, :, pos]
            delta = (
                donor[swap, :, start:, pos].float() - raw[swap, :, start:, pos].float()
            )
            moved = (
                translated[move, :, start:, pos].float()
                - raw[move, :, start:, pos].float()
            )
            pair = []
            for row, change in ((move, moved), (rot, edge.rotate(delta))):
                adjusted, record = edge.match(raw[row, :, start:, pos], change, delta)
                out[row, :, start:, pos] = adjusted
                pair.append(record)
            geometry.append(torch.stack(pair))
        records = [swap, remove, repair]
        damage.append(
            edge.length((out[records].float() - raw[records].float()).flatten(-2))
        )
        for pos in positions:
            out[repair, :, :, pos] = restored[repair, :, :, pos]
        for pos in {-3, -2} - set(positions):
            ids = [swap, remove, move, rot, repair]
            check(out[ids, :, :, pos].equal(raw[ids, :, :, pos]), "wrong destination")
    check(
        out[0].equal(raw[0])
        and out[:, :, :start].equal(raw[:, :, :start])
        and out[..., :-3].equal(raw[..., :-3])
        and out[:-1, :, :, -1].equal(raw[:-1, :, :, -1])
        and out[REPAIRED].equal(raw[REPAIRED]),
        "changed untargeted value",
    )
    return out.flatten(0, 1), torch.stack(damage), torch.stack(geometry)


def neutral(layer, b, h, e, checks):
    checks.append({"reads": []})
    return r.previous.st.forward(layer, b, h)


def boundary(h, e, i):
    z = pack(h)
    if i < 32:
        check(z.equal(z[0].expand_as(z)), "initial state")
        return
    check(z[REPAIRED].equal(z[0].expand(len(REPAIRED), -1, -1, -1)), "replay drift")
    check(
        z[..., :-3, :].equal(z[0, ..., :-3, :].expand_as(z[..., :-3, :])),
        "upstream drift",
    )
    last = z[LAST, :, -1].clone()
    z[LAST, :, :-1] = z[0, :, :-1].clone()
    check(z[LAST, :, -1].equal(last), "changed final")


def run(dest, packed, source, folder, job, key="fork"):
    study = p.Study(key)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    r.g.drive(
        dest,
        packed,
        source,
        job,
        study,
        study.key,
        r.g.schedule,
        neutral,
        boundary,
        reader=partial(
            edge.receive, source=source, index=index, cache={}, intervention=apply
        ),
    )


if __name__ == "__main__":
    run(**vars(r.g.engine.base.cli().parse_args()))
