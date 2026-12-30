"""Recompute open writes, hold closed products at native and verify exact reopening."""

import json
from contextlib import ExitStack
from unittest.mock import patch

from experiments.cale import full, preflight
from experiments.cale import pivot_filament_gpu as f
from experiments.cale import pivot_spine as p
from experiments.cale.causal_stats import check

s = f.s
g = s.g
prior = s.base.cube.prior
early_native = s.early
late_native = prior.late


def product(value, gain):
    return (value.unsqueeze(-2) * gain.unsqueeze(-1)).flatten(-2)


def early(layer, t, i, plan, build):
    writes = []

    def connection(_, args, out):
        writes.append([out[1][:, -1].clone(), out[2][:, -1].clone()])

    def mlp(_, args, out):
        writes[-1].append(out[:, -1].clone())

    with (
        layer.mlp_hyper_connection.register_forward_hook(connection),
        layer.mlp.register_forward_hook(mlp),
    ):
        early_native(layer, t, i, plan, build)
    check(len(writes) == len(plan.ARMS) + 1, "capture 38")
    held = {}
    for k, (res, gain, v) in zip((*plan.ARMS, "undo.undo"), writes, strict=True):
        check((res + product(v, gain)).cpu().equal(t["tails"][k]), "38 product replay")
        if k in p.SOURCES:
            held[k] = (res + product(writes[0][2], writes[0][1])).cpu()
    t["held"] = held


def substitute(x, value):
    z = x.clone()
    z[:, -1] = value
    return z


def hooks(stack, layer, ref, mask, capture):
    def bind(module, bit, field, is_gain):
        def hook(_, args, out):
            v = out[2] if is_gain else out[0] if isinstance(out, tuple) else out
            if capture:
                ref[field] = v[:, -1].clone()
            elif not mask & bit:
                changed = substitute(v, ref[field])
                if is_gain:
                    return out[0], out[1], changed
                return (changed, *out[1:]) if isinstance(out, tuple) else changed

        stack.enter_context(module.register_forward_hook(hook))

    bind(layer.attn_hyper_connection, 2, "attn_gain", True)
    bind(layer.self_attn, 2, "attn", False)
    bind(layer.mlp_hyper_connection, 4, "mlp_gain", True)
    bind(layer.mlp, 4, "mlp", False)


def path(layer, lm, head, t):
    b = t["b"][0]
    clean = t["states"]["clean"]
    tails = t["tails"]
    held = t.pop("held")
    grid = layer.mlp.experts
    layer.mlp.experts = prior.ReusePrefix(grid)
    ref = {}
    scores = {}

    def execute(k, mask, capture=False, peer_prefix=False):
        h = clean.clone()
        if peer_prefix:
            h[:, :-1] = s.peer(clean[:, :-1])
        h[:, -1] = tails[k] if mask & 1 else held[k]
        with ExitStack() as stack:
            hooks(stack, layer, ref, mask, capture)
            y = g.st.forward(layer, b, h)
        if mask == 0:
            expected = h[:, -1].to(y.device) + product(ref["attn"], ref["attn_gain"])
            expected = expected + product(ref["mlp"], ref["mlp_gain"])
            check(y[:, -1].equal(expected), "bypass replay")
        return y, g.base.output(lm, head, y, b)

    try:
        original, scores[p.NATIVE] = execute(p.NATIVE, 7, True)
        check(len(ref) == 4, "39 reference")
        for k in p.SOURCES:
            for m in range(8):
                y, scores[p.arm(k, m)] = execute(k, m)
                check(y[:, :-1].equal(original[:, :-1]), "fixed prefix")
            restored, rec = execute(k, 7)
            check(restored.equal(y) and rec == scores[k], "open replay")
    finally:
        layer.mlp.experts = grid
    for k in (p.NATIVE, *p.SOURCES):
        y, scores[k + ".prefix"] = execute(k, 7, peer_prefix=True)
        check(y[:, :-1].equal(s.peer(original[:, :-1])), "peer prefix")
    check(tuple(scores) == p.ARMS, "paths")
    return scores


def run(dest, packed, source, folder, job):
    out = dest.parent / "pivot-416" / f"spine-{job}.json"
    check(
        out.parent.is_dir()
        and not out.exists()
        and preflight.read(p.ROOT / "pivot-spine-inputs.json") == p.spec(),
        "416 output",
    )
    records = []

    def late(layer, lm, head, t):
        scores = path(layer, lm, head, t)
        late_native(layer, lm, head, t)
        check(
            all(scores[k] == t["out"]["scores"][k] for k in (p.NATIVE, *p.SOURCES)),
            "shared scores",
        )
        records.append({"scores": scores, "turns": {}})

    with patch.object(s, "early", early), patch.object(prior, "late", late):
        f.run(dest, packed, source, folder, job)
    main = preflight.read(dest / f"filament-{job}.json")
    check(len(records) == 24 and main["spec"] == p.prev.spec(), "415 coverage")
    main.update(spec=p.spec(), rows=records)
    full.atomic(out, json.dumps(main, separators=(",", ":"), allow_nan=False) + "\n")
    print("paired", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
