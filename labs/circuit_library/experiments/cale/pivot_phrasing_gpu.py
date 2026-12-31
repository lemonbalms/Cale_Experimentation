"""Change the V source in each of four natural prompts, then patch its interaction."""

from functools import partial

import torch

from experiments.cale import pivot_graft_gpu as prior
from experiments.cale import pivot_newline_gpu as lines
from experiments.cale import pivot_phrasing as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check

core, base, parts = prior.core, prior.base, prior.previous.parts


def edits(x, other, basis):
    """The two dictionaries must be oriented to the same placement at opposite cues."""
    ref = x["native"]
    values = dict(x)
    d = {}
    for key, corner in p.CONDITIONS.items():
        label = p.arm(*corner)
        a = x[label].double()
        m, q, layout, d[key] = parts(x[label], other[label])
        if key == "base":
            values["flip"] = a - 2 * d[key]
            values["query"] = a - 2 * q
            values["layout"] = a - 2 * layout
        for name, v in zip(p.DROPS, (m, layout, d[key], m + d[key]), strict=True):
            cut = (v @ basis) @ basis.T
            values[key + "." + name] = a - cut
            check(
                (values[key + "." + name] + cut).to(ref.dtype).equal(x[label]),
                "drop repair",
            )
    swap = x[p.arm(*p.CONDITIONS["swap"])].double()
    for key in p.CONDITIONS:
        if "_" not in key:
            continue
        anchor, origin = (
            ("base", ref.double()) if key.startswith("put_") else ("swap", swap)
        )
        values["only_" + key] = origin + (d[key] - d[anchor])
    values["restoreD"] = swap + (d["base"] - d["swap"])
    values["restoreRest"] = ref.double() + (d["swap"] - d["base"])
    check(
        torch.allclose(
            values["restoreD"] + values["restoreRest"],
            ref.double() + swap,
            rtol=0,
            atol=1e-10,
        ),
        "complement",
    )
    return {k: v.to(ref.dtype) for k, v in values.items()}


def project(w, full, values):
    ix = base.columns([7]).to(w.device)
    inputs = []
    for v in values.values():
        a = full.index_copy(1, ix, v)
        check(a.index_copy(1, ix, prior.columns(full)).equal(full), "unhook head")
        inputs.append(a)
    out = []
    for start in range(0, len(inputs), 64):
        out.extend(base.project(w, *inputs[start : start + 64]).unbind())
    grid = dict(zip(values, out, strict=True))
    sizes = {}
    for name, ref in (("matchQ", "query"), ("matchL", "layout")):
        grid[name], norms = prior.prior.scale_to(
            grid["native"], grid["flip"], grid[ref]
        )
        sizes[name] = norms.tolist()
    check(
        set(grid) == set(p.NAMES) and grid["native"].equal(base.project(w, full)[0]),
        "projection",
    )
    return {k: grid[k] for k in p.NAMES}, sizes


def replay(layer, pair, operators, head, job, *, source, folder, cache, design):
    w = layer.self_attn.o_proj.weight
    if not cache:
        letters = prior.prior.old.source_rows(source)
        check(letters.equal(head.weight[32:90].cpu()), "original readout rows")
        matrices, info = prior.previous.maps(w.cpu(), letters, folder, job)
        cache.update(
            axis=matrices[7][0].to(w.device),
            basis=matrices[7][1].to(w.device),
            info=info,
        )
    a, b = [t["b"][0]["x"] for t in pair]
    check((a[:, 23] != b[:, 23]).all() and (a != b).sum() == 64, "paired cues")
    snapshots = [core.attn.snapshot(layer, t, operators) for t in pair]
    att = layer.self_attn
    checks = lines.inspect(att, pair, snapshots)
    heads = [t["input"]["heads"].cuda() for t in pair]
    inputs = []
    for j, src in enumerate(snapshots):
        other = snapshots[1 - j]
        records = core.observe(att, src, other, p)
        check(
            records[p.CONDITIONS["base"]][1].equal(heads[j])
            and records[1, 1, "all", "all"][1].equal(heads[1 - j])
            and core.attn.replay(att, src, other, 0).equal(heads[j]),
            "natural endpoints",
        )
        inputs.append(
            {p.arm(*k): prior.columns(records[k][1]).clone() for k in p.CORNERS}
        )
        del records
    for j, t in enumerate(pair):
        x = inputs[j]
        states = edits(x, inputs[1 - j], cache["basis"])
        values, dose = project(w, heads[j], states)
        labels = core.shared.endpoint(t, job, w.device, design) - 32
        axis = cache["axis"]
        contrast = axis[labels[:, 0]] - axis[labels[:, 1]]
        scores = (torch.stack(list(x.values())).double() * contrast).sum(-1)
        # Original vocabulary contrasts are sufficient for an independent
        # recomputation of M/Q/L/D in every edited condition.
        signals = (
            torch.stack([x[p.arm(*v)] for v in p.CONDITIONS.values()]).double() @ axis.T
        )
        core.shared.bridge.layer35(
            layer, t, values, prepare=partial(core.prepare, design=p)
        )
        t["out"].update(
            post=scores.tolist(),
            signals=signals.tolist(),
            dose=dose,
            axes=cache["info"],
            **checks,
        )


if __name__ == "__main__":
    from experiments.cale import pivot_phrasing_verify as verify

    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    args = vars(core.shared.port.cli.cli().parse_args())
    part = p.shard(args["dest"])
    prior.prior.old.check_letters(preflight.check_tokenizer(args["packed"]))
    core.shared.run(
        **args,
        design=part,
        inputs=part.inputs,
        tokens=verify.TOKENS[part.part],
        replay_pair=partial(
            replay, source=args["source"], folder=args["folder"], cache={}, design=part
        ),
    )
