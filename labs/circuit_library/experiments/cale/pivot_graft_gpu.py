"""Donor identity, sign and upper-case factorial edits at the last gated head."""

from functools import partial
from types import SimpleNamespace

import torch

from experiments.cale import pivot_graft as p
from experiments.cale import pivot_parity_gpu as previous
from experiments.cale import preflight
from experiments.cale.causal_stats import check

core, base, prior = previous.core, previous.base, previous.prior


def columns(x):
    return x[:, 7 * 256 : 8 * 256]


def ablate(w, u):
    ix = base.columns([7]).to(w.device)
    original = w.index_select(1, ix)
    old = original.double()
    out = w.index_copy(1, ix, (old - old @ u @ u.T).to(w.dtype))
    check(out.index_copy(1, ix, original).equal(w), "weight repair")
    return out


def choices(x, cue, donors, basis):
    parts = previous.parts(x, cue)
    a = x.double()
    _, q, l, d = parts
    cut = a - d
    projected = [v @ basis @ basis.T for v in parts]
    check(
        torch.allclose(sum(projected), a @ basis @ basis.T, rtol=0, atol=1e-10),
        "complete readout",
    )
    grid = {"native": a}
    for mask in range(1, 16):
        removed = sum(v for i, v in enumerate(projected) if mask & (1 << i))
        grid[p.MASKS[mask]] = a - removed
        check((grid[p.MASKS[mask]] + removed).to(x.dtype).equal(x), "mask undo")
    grid.update(cut=cut, flip=a - 2 * d, flipQ=a - 2 * q, flipL=a - 2 * l)
    check(set(donors) == {"same", "cross", "novel"}, "donor list")
    for key, v in {**donors, "query": q, "order": l}.items():
        check(v.shape == cut.shape and torch.isfinite(v).all(), "donor layout")
        if key in donors:
            check(
                torch.allclose(previous.opposite(v), -v, atol=1e-12, rtol=0),
                "reversed endpoints",
            )
        grid[key + "P"] = cut + v
        grid[key + "N"] = cut - v
        check(
            torch.allclose(
                grid[key + "P"] + grid[key + "N"], 2 * cut, rtol=0, atol=1e-10
            ),
            "paired insertions",
        )
    check((cut + d).to(x.dtype).equal(x), "exact repair")
    return {k: v.to(x.dtype) for k, v in grid.items()}, d


def project(w, masked, full, cue, donors, basis):
    x = columns(full)
    selected, d = choices(x, columns(cue), donors, basis)
    ix = base.columns([7]).to(w.device)
    states = []
    for item in selected.values():
        changed = full.index_copy(1, ix, item)
        check(changed.index_copy(1, ix, x).equal(full), "head repair")
        states.append(changed)
    grid = base.project(w, *states)
    y = dict(zip(selected, grid.unbind(), strict=True))
    y["weight"] = base.project(masked, full)[0]
    check(y["native"].equal(base.project(w, full)[0]), "projection rollback")
    controls = {}
    refs = {"homeQ": ("native", "flip", "flipQ"), "homeL": ("native", "flip", "flipL")}
    refs.update(
        {
            "size_" + k: ("cut", "native" if k.endswith("P") else "flip", k)
            for k in p.PAIRS
        }
    )
    for k, (origin, target, ref) in refs.items():
        y[k], sizes = prior.scale_to(y[origin], y[target], y[ref])
        controls[k] = sizes.tolist()
    check(set(y) == set(p.NAMES), "all states")
    return {k: y[k] for k in p.NAMES}, d, controls


def donors_for(i):
    return {"same": p.donor(i), "cross": p.donor(i) ^ 2, "novel": p.donor(i, True)}


def replay(layer, pair, operators, head, job, *, source, dest, folder, cache):
    w = layer.self_attn.o_proj.weight
    if not cache:
        letters = prior.old.source_rows(source)
        check(letters.equal(head.weight[32:90].cpu()), "readout rows")
        matrices, info = previous.maps(w.cpu(), letters, folder, job)
        axis, basis = matrices[7]
        masked = ablate(w.cpu(), basis)
        cache.update(
            axis=axis.to(w.device),
            basis=basis.to(w.device),
            axes=info,
            op=masked.to(w.device),
            edited=prior.sha(masked),
            seals=preflight.read(dest / f"prefix-{job}.json")["rows"],
        )
    seals = cache["seals"]
    src = [t["input"]["heads"].cuda() for t in pair]
    snaps = [core.attn.snapshot(layer, t, operators) for t in pair]
    a, b = [t["b"][0]["x"] for t in pair]
    check((a[:, 23] != b[:, 23]).all() and (a != b).sum() == 64, "cue pair")

    def read(n):
        return (
            columns(base.pre.restore(folder, job, n, seals[n])["heads"])
            .contiguous()
            .cuda()
        )

    deltas = {}
    if pair[0]["n"] < p.HOLDOUT:
        for k, n in donors_for(pair[0]["n"]).items():
            deltas[k] = previous.parts(read(n), read(n ^ 1))[-1]
    for j, t in enumerate(pair):
        i = t["n"]
        u, v = src[j], src[1 - j]
        check(
            core.attn.replay(layer.self_attn, snaps[j], snaps[1 - j], 0).equal(u)
            and core.attn.replay(layer.self_attn, snaps[j], snaps[1 - j], 15).equal(v),
            "native replay",
        )
        if i < p.HOLDOUT:
            signed = {k: (-d if j else d) for k, d in deltas.items()}
            y, delta, controls = project(w, cache["op"], u, v, signed, cache["basis"])
            donor = {k: [seals[n], seals[n ^ 1]] for k, n in donors_for(i).items()}
        else:
            y = {"native": base.project(w, u)[0]}
            delta = previous.parts(columns(u), columns(v))[-1]
            donor, controls = {}, {}
        signal = torch.stack(
            [columns(u).double() @ cache["axis"].T, delta @ cache["axis"].T], 1
        )
        design = SimpleNamespace(NAMES=p.row_names(i))
        core.shared.bridge.layer35(
            layer, t, y, prepare=partial(core.prepare, design=design)
        )
        t["out"].update(
            axes=cache["axes"],
            edited=cache["edited"],
            donor=donor,
            dose=controls,
            signals=signal.cpu().tolist(),
        )


def score_novel(lm, head, t, job, read, grid):
    i = t["n"]
    if i >= p.HOLDOUT:
        return
    pos = p.position(i)
    ids = torch.tensor(
        [
            [ord(w[pos]) - 33, ord(w[5 - pos]) - 33]
            for pair in p.words(p.donor(i, True))[job::3]
            for w in pair
        ],
        device=head.weight.device,
    )
    extra = {k: core.shared.score(lm, head, grid[k].cuda(), ids) for k in p.AUX}
    check(
        all(
            a[2:6] == b[2:6]
            for k in p.AUX
            for a, b in zip(extra[k], t["out"][read][k], strict=True)
        ),
        "same final vocabulary",
    )
    t["out"].setdefault("novel", {})[read] = {
        k: [v[:2] for v in rows] for k, rows in extra.items()
    }


if __name__ == "__main__":
    from experiments.cale import pivot_graft_verify as verify

    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    args = vars(core.shared.port.cli.cli().parse_args())
    prior.old.check_letters(preflight.check_tokenizer(args["packed"]))
    core.shared.run(
        **args,
        design=p,
        inputs=verify.INPUTS,
        tokens=verify.TOKENS,
        replay_pair=partial(
            replay,
            cache={},
            source=args["source"],
            dest=args["dest"],
            folder=args["folder"],
        ),
        measure=score_novel,
    )
