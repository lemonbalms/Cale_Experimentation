"""Independent, exact four-state contrasts in gated head outputs, before o_proj."""

from functools import partial

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_concord_weights as prior
from experiments.cale import pivot_parity as p
from experiments.cale import pivot_strait_gpu as core
from experiments.cale import preflight
from experiments.cale.causal_stats import check

base = core.base


def opposite(x):
    check(x.shape[0] == 64, "paired order")
    return x.reshape(32, 2, -1).flip(1).reshape(x.shape)


def parts(x, y):
    """All rows are oriented to their own recipient, even for the second question."""
    a, b = x.double(), y.double()
    c, d = opposite(a), opposite(b)
    m = (a + b + c + d) / 4
    q = (a - b + c - d) / 4
    layout = (a + b - c - d) / 4
    cross = (a - b - c + d) / 4
    for got, expected in [
        (m + q + layout + cross, a),
        (m - q + layout - cross, b),
        (m + q - layout - cross, c),
        (m - q - layout + cross, d),
    ]:
        check(
            torch.allclose(got, expected, atol=1e-12, rtol=1e-12)
            and got.to(x.dtype).equal(expected.to(x.dtype)),
            "recover all corners",
        )
    return m, q, layout, cross


def choices(x, y, other, candidate):
    m, q, l, d = parts(x, y)
    a = x.double()
    selected = candidate(d)
    values = {
        "cut": a - d,
        "flip": a - 2 * d,
        "base": m,
        "add": m + d,
        "negative": m - d,
        "query": a - 2 * q,
        "layout": a - 2 * l,
        "cue": y,
        "order": opposite(x),
        "same": opposite(y),
        "borrow": a - d + other,
        "reverse": a - d - other,
        "readCut": a - selected,
        "readFlip": a - 2 * selected,
        "restFlip": a - 2 * (d - selected),
    }
    check(
        tuple(values) == p.EDIT
        and (values["cue"].double() + 2 * d)
        .to(x.dtype)
        .equal(values["query"].to(x.dtype))
        and (values["order"].double() + 2 * d)
        .to(x.dtype)
        .equal(values["layout"].to(x.dtype))
        and (values["cut"] + d).to(x.dtype).equal(x)
        and torch.allclose(
            values["readFlip"] + values["restFlip"] - a,
            values["flip"],
            atol=1e-10,
            rtol=0,
        ),
        "component undo",
    )
    return {k: v.to(x.dtype) for k, v in values.items()}, d


def maps(w, letters, folder, job):
    vocab = letters[:26].double()
    vocab -= vocab.mean(0)
    pieces = {}
    for h in p.HEADS:
        t = w.index_select(1, base.columns([h]))
        pieces[str(h)] = t.contiguous()
        pieces[f"basis{h}"] = prior.old.basis(
            letters[:26].double(), t.double()
        ).contiguous()
    path = folder / f"axes-{job}.safetensors"
    if not path.exists():
        save_file(pieces, str(path))
    saved = load_file(str(path))
    check(
        set(saved) == set(pieces)
        and all(
            v.equal(saved[k]) and v.dtype == saved[k].dtype for k, v in pieces.items()
        ),
        "readout archive",
    )
    out = {}
    for h in p.HEADS:
        axis = vocab @ saved[str(h)].double()
        basis = saved[f"basis{h}"]
        check(
            torch.allclose(axis @ basis @ basis.T, axis, atol=1e-10, rtol=0),
            "letter space",
        )
        out[h] = (axis, basis)
    return out, {
        **{k: prior.sha(v) for k, v in saved.items()},
        "letters": prior.sha(letters),
        "projection": prior.sha(w),
    }


def component(inputs, readouts):
    vals = []
    for x, (_, basis) in zip(inputs.split(256, dim=1), readouts, strict=True):
        vals.append(x @ basis @ basis.T)
    return torch.cat(vals, dim=1)


def controls(original, edited, key):
    d = edited[key + "flip"].double() - original.double()
    a, b = d.chunk(2, -1)
    rotate = torch.cat([b, -a], dim=1)
    check(
        torch.allclose(
            (rotate * d).sum(1), torch.zeros_like(d[:, 0]), atol=1e-10, rtol=0
        ),
        "orthogonal",
    )
    dose = {}
    for suffix, direction in zip(
        p.MATCH,
        (
            edited[key + "query"],
            edited[key + "layout"],
            original.double() + rotate,
            original.double() - rotate,
        ),
        strict=True,
    ):
        y, stats = prior.scale_to(original, edited[key + "flip"], direction)
        edited[key + suffix] = y
        dose[suffix] = stats.tolist()
    return dose


def project(w, full, cue, donor, readouts):
    x = [full]
    labels = ["native"]
    signals = {}
    for group, hs in p.GROUPS.items():
        ix = base.columns(list(hs)).to(w.device)
        maps = [readouts[h] for h in hs]
        aligned = full.index_select(1, ix)
        other = donor.index_select(1, ix)
        new, d = choices(
            aligned, cue.index_select(1, ix), other, partial(component, readouts=maps)
        )
        direct = torch.cat([v[0] for v in maps], dim=-1)
        signals[group] = (
            torch.stack((aligned.double() @ direct.T, d @ direct.T), dim=1)
            .cpu()
            .tolist()
        )
        for key, features in new.items():
            changed = full.index_copy(1, ix, features)
            check(
                changed.index_copy(1, ix, aligned).equal(full), "unchanged other heads"
            )
            labels.append(group + "." + key)
            x.append(changed)
    grid = base.project(w, *x)
    y = dict(zip(labels, grid.unbind(), strict=True))
    dose = {name: controls(y["native"], y, name + ".") for name in p.GROUPS}
    check(
        set(y) == set(p.NAMES) and base.project(w, full)[0].equal(y["native"]),
        "readout rollback",
    )
    return {name: y[name] for name in p.NAMES}, signals, dose


def replay(layer, pair, operators, head, job, *, source, dest, folder, cache):
    w = layer.self_attn.o_proj.weight
    if not cache:
        letters = prior.old.source_rows(source)
        check(letters.equal(head.weight[32:90].cpu()), "upper rows")
        matrices, info = maps(w.cpu(), letters, folder, job)
        cache["maps"] = {
            h: (a.to(w.device), u.to(w.device)) for h, (a, u) in matrices.items()
        }
        cache["info"] = info
        cache["seals"] = preflight.read(dest / f"prefix-{job}.json")["rows"]
    src = [t["input"]["heads"].cuda() for t in pair]
    other = [
        base.pre.restore(folder, job, t["n"] ^ 2, cache["seals"][t["n"] ^ 2])[
            "heads"
        ].cuda()
        for t in pair
    ]
    snaps = [core.attn.snapshot(layer, t, operators) for t in pair]
    a, b = [t["b"][0]["x"] for t in pair]
    check((a[:, 23] != b[:, 23]).all() and (a != b).sum() == 64, "question")
    for j, t in enumerate(pair):
        check(
            core.attn.replay(layer.self_attn, snaps[j], snaps[1 - j], 0).equal(src[j])
            and core.attn.replay(layer.self_attn, snaps[j], snaps[1 - j], 15).equal(
                src[1 - j]
            ),
            "natural replay",
        )
        frame_delta = parts(other[j], other[1 - j])[-1]
        y, signals, dose = project(w, src[j], src[1 - j], frame_delta, cache["maps"])
        core.shared.bridge.layer35(layer, t, y, prepare=partial(core.prepare, design=p))
        t["out"].update(
            axes=cache["info"],
            signals=signals,
            dose=dose,
            donor=cache["seals"][t["n"] ^ 2],
        )


if __name__ == "__main__":
    from experiments.cale import pivot_parity_verify as verify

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
    )
