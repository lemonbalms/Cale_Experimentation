"""Replay the two heads on common prompts and the full original vocabulary."""

from functools import partial

import torch

from experiments.cale import pivot_concord as p
from experiments.cale import pivot_concord_weights as weights
from experiments.cale import pivot_newline_gpu as paired
from experiments.cale import pivot_strait_gpu as core
from experiments.cale.causal_stats import check

INPUTS = "pivot-concord-inputs.json"
TOKENS = (
    "0f11ca0ac639d77bb955ba549bda3b727134f5a34de8f02e8d0ab49534e19bb8",
    "642eabd2f2b04692ebb30083c23c36d3e6ebc6430ef88f755419c172b415071d",
    "ea3b7bbd0bd0c80ef0671f1223e3580227b4bd889dcff54c3b96e4b033d26536",
)


def attention(att, src, donor, heads, other):
    cols = {
        key: core.base.columns(list(ids)).to(heads.device)
        for key, ids in (("seven", (7,)), ("six", (6,)), ("both", p.HEADS))
    }
    x = {key: [] for key in cols}
    for q, k, v in p.CORE + p.EXTRA:
        other_input = {
            "q": donor["q"],
            "k": core.splice(src["k"], donor["k"], k, p),
            "v": core.splice(src["v"], donor["v"], v, p),
        }
        new = core.attn.replay(att, src, other_input, 12 + q)
        x["seven"].append(core.base.exchange(heads, new, cols["seven"]))
        if len(x["seven"]) <= len(p.CORE):
            for name in ("six", "both"):
                x[name].append(core.base.exchange(heads, new, cols[name]))
            check(
                x["both"][-1].equal(
                    core.base.exchange(x["six"][-1], x["seven"][-1], cols["seven"])
                ),
                "joint merge",
            )
    check(
        all(items[0].equal(heads) for items in x.values())
        and core.attn.replay(att, src, donor, 15).equal(other)
        and core.attn.replay(att, src, donor, 0).equal(heads),
        "replayed attention",
    )
    return x


def projections(w, ops, x):
    seven = x["seven"]
    unedited = core.base.project(w, *seven)
    n = len(p.CORE)
    y = {}
    for e in (*p.prior.STATES, *p.BANDS):
        y[e] = core.base.project(ops[e], *seven[:n])
    check(y["restore"].equal(unedited[:n]), "unedited projection")
    dose = {}
    for e, (treatment, control) in p.MATCHES.items():
        y[e], sizes = weights.scale_to(y["restore"], y[treatment], y[control])
        dose[e] = sizes.cpu().tolist()
    keys = {(): "restore", (6,): "sixOff", (7,): "cut", p.HEADS: "bothOff"}
    for name, (heads, cut) in p.JOINT.items():
        y[name] = core.base.project(
            ops[keys[cut]], *x["both" if len(heads) == 2 else "six"]
        )
    for a, b in [
        ("six", "restore"),
        ("both", "restore"),
        ("both7", "cut"),
        ("sixOff", "both6"),
    ]:
        check(y[a][0].equal(y[b][0]), "same unexchanged input")
    check(
        tuple(y) == p.STATES and core.base.project(w, *seven).equal(unedited),
        "operator restoration",
    )
    out = {
        p.arm(e, *c): t
        for e, points in y.items()
        for c, t in zip(p.CORE, points.unbind(), strict=True)
    }
    out.update(
        {
            p.arm("restore", *c): t
            for c, t in zip(p.EXTRA, unedited[n:].unbind(), strict=True)
        }
    )
    return out, dose


def replay_pair(layer, pair, operators, head, job, *, cache, source, folder):
    att = layer.self_attn
    w = att.o_proj.weight
    if not cache:
        rows = weights.old.source_rows(source)
        check(rows.equal(head.weight[32:90].cpu()), "readout")
        ops, meta = weights.build(w.cpu(), rows, folder, job)
        cache.update(ops={k: v.to(w.device) for k, v in ops.items()}, meta=meta)
    a, b = [t["b"][0]["x"] for t in pair]
    check(
        (a[:, 23] != b[:, 23]).all()
        and (a != b).sum() == 64
        and pair[0]["n"] ^ 1 == pair[1]["n"],
        "cue pair",
    )
    snaps = [core.attn.snapshot(layer, t, operators) for t in pair]
    details = paired.inspect(att, pair, snaps)
    heads = [t["input"]["heads"].cuda() for t in pair]
    for j, t in enumerate(pair):
        x = attention(att, snaps[j], snaps[1 - j], heads[j], heads[1 - j])
        values, dose = projections(w, cache["ops"], x)
        del x
        core.shared.bridge.layer35(
            layer, t, values, prepare=partial(core.prepare, design=p)
        )
        t["out"].update(weights=cache["meta"], matched=dose, **details)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    args = vars(core.shared.port.cli.cli().parse_args())
    weights.old.check_letters(core.shared.preflight.check_tokenizer(args["packed"]))
    core.shared.run(
        **args,
        design=p,
        inputs=INPUTS,
        tokens=TOKENS,
        replay_pair=partial(
            replay_pair, cache={}, source=args["source"], folder=args["folder"]
        ),
    )
