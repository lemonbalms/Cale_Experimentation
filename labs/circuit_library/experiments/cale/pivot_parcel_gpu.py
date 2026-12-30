"""Run two separate sets of edits on a common unmodified trunk and assert their overlap."""

import json
from unittest.mock import patch

from experiments.cale import full, preflight
from experiments.cale import pivot_inlet_gpu as inlet
from experiments.cale import pivot_parcel as p
from experiments.cale import pivot_stencil_gpu as s
from experiments.cale import pivot_weave_gpu as w
from experiments.cale.causal_stats import check

arrow, g, base, peer = s.arrow, s.g, s.base, s.arrow.peer


def factorial(norm, mixed, z):
    return norm(mixed, peer(z)), norm(peer(mixed), z)


def compute(layer, t, u):
    c, scan = s.deposit.collect(layer, t)
    x = t["heads"][:, 5]
    norm = layer.linear_attn.norm
    z = c["gate"]
    post = c["v"][:, :, 5]
    h = w.signals(c["core"], z, norm)
    check(h["x"].equal(x) and post[:, :55].equal(peer(post[:, :55])), "unmodified")

    def core(v):
        value = c["v"].clone()
        value[:, :, 5] = v
        out, state = scan(c["q"], c["k"], value, g=c["g"], beta=c["beta"], **c["kw"])
        check(state is None, "no state")
        return out[:, -1, 5].clone()

    edits = {
        "native.clean": x,
        "native.swap": h["y"],
        "gate": h["w"],
        "core": h["z"],
        "all": norm(core(peer(post)), z),
    }
    turns = {}
    changed = {}
    for tag, slots in p.GROUPS.items():
        v = s.swap(post, slots)
        changed[tag] = core(v)
        edits[tag + ".only"] = norm(changed[tag], z)
        edits[tag + ".omit"] = norm(core(peer(v)), z)
    tail = changed["tail"]
    combined, other = factorial(norm, tail, z)
    check(peer(combined).equal(other), "reversed complement")
    edits.update(combined=combined, other=other)
    for tag, idx in {**p.GROUPS, "all": s.p.ALL}.items():
        variants, turns[tag] = s.controls(post, idx)
        for sense, alt in variants.items():
            raw = core(alt)
            edits[tag + "." + sense] = norm(raw, z)
            if tag == "tail":
                edits["tail_given_gate." + sense] = norm(raw, peer(z))
    plus, minus, geometry = arrow.rotate(z, peer(z))
    turns["gate"] = geometry.tolist()
    for sense, v in (("plus", plus), ("minus", minus)):
        edits["gate." + sense] = norm(c["core"], v)
        edits["gate_given_tail." + sense] = norm(tail, v)
    split, _, geometry = inlet.after(x, combined, u)
    edits.update(split)
    turns.update(axis=geometry[:, 0].tolist(), back=geometry[:, 1].tolist())
    idx = p.GROUPS["tail"]
    restored = core(s.swap(s.swap(post, idx), idx))
    check(
        restored.equal(c["core"])
        and norm(restored, peer(peer(z))).equal(x)
        and set(edits) == set(p.ARMS)
        and set(turns) == set(p.CONTROLS),
        "reset",
    )
    return s.record(edits, turns, x, u)


def overlap(a, b):
    mapping = {
        "native.clean": "native.clean",
        "native.swap": "native.swap",
        "core": "0.z",
        "gate": "0.w",
    }
    return all(a[k] == b[v] for k, v in mapping.items())


def run(dest, packed, source, folder, job):
    path = dest.parent / "pivot-413" / f"parcel-{job}.json"
    check(
        not path.exists()
        and path.parent.is_dir()
        and preflight.read(p.ROOT / "pivot-parcel-inputs.json") == p.spec(),
        "413 destination",
    )
    axes = arrow.directions(p.ROOT)
    records = {}

    def operate(layer, slots):
        for i, t in enumerate(slots):
            trial = dict(t)
            w.early(layer, t)
            arrow.apply(
                layer, trial, *compute(layer, trial, axes[0].to(trial["heads"].device))
            )
            check(trial["states"]["clean"].equal(t["states"]["clean"]), "shared trunk")
            t["extra"] = i, trial["tails"], trial["record"]

    def finish(layer, lm, head, t):
        i, tails, record = t.pop("extra")
        other = dict(t, tails=tails, record=record, states=t["states"].copy())
        w.late(layer, lm, head, t)
        w.late_native(layer, lm, head, other)
        check(overlap(other["out"]["scores"], t["out"]["scores"]), "cross-study scores")
        records[i] = other["out"]

    with patch.object(base.cube.prior, "late", finish):
        base.execute(
            p.shared, dest, packed, source, job, "weave", 412, "lattice", operate
        )
    main = preflight.read(dest / f"weave-{job}.json")
    check(len(records) == 24 and main["spec"] == p.shared.spec(), "shared spec")
    main.update(spec=p.spec(), rows=[records[i] for i in range(24)])
    full.atomic(path, json.dumps(main, separators=(",", ":"), allow_nan=False) + "\n")
    print("paired", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
