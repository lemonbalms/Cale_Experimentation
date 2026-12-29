"""Cross L18 weight removals with the actual L19 gated expert write."""

import time
from functools import partial

import torch
from torch.nn import functional as F

from experiments.cale import axis_runtime as rt
from experiments.cale import causal_headjoint as p
from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def matrices(w, width):
    bank = {}
    sizes = {}
    slices = w.unflatten(1, (-1, width))
    for name in p.NAMES:
        ids = p.ids(name)
        sub = slices[:, ids, :].clone()
        matrix = w.clone()
        view = matrix.unflatten(1, (-1, width))
        view[:, ids, :] = 0
        sizes[name] = float((w.double() - matrix.double()).norm())
        bank[name] = matrix
        if name == "four_target":
            restored = matrix.clone()
            restored.unflatten(1, (-1, width))[:, ids, :] = sub
            check(torch.equal(restored, w), "column restore")
            bank["restore"] = restored
    for g in p.BLOCKS:
        x, y, z = [sizes[g + "_" + k] for k in p.SETS]
        check(max(abs(y / x - 1), abs(z / x - 1)) < 0.01, "control norm")
    return bank, sizes


def project(module, args, out, *, bank):
    check(module.bias is None, "bias")
    n = len(p.EARLY)
    parts = list(out.chunk(n))
    check(
        all(torch.equal(x, args[0][: len(parts[0])]) for x in args[0].chunk(n)),
        "different inputs",
    )
    for tag, w in bank.items():
        j = p.EARLY.index(tag)
        v = F.linear(args[0], w)
        if tag == "restore":
            check(torch.equal(v, out), "matrix reconstruction")
        parts[j] = v.chunk(n)[j].clone()
    return torch.cat(parts)


def intervene(z, h, inj, site, log, mu):
    check(torch.equal(z[:, site], h + inj), "pre-clamp arithmetic")

    def index(t):
        return dict(zip(p.EARLY, t.chunk(len(p.EARLY)), strict=True))

    d, enter, write = [index(t) for t in (z, h, inj)]

    def project(t):
        return (rt.dot(t, mu) / mu.square().sum()).tolist()

    log["incoming"] = {k: project(v) for k, v in enter.items()}
    log["rotations"] = {}
    for k in p.NAMES:
        fixed = enter[k] + write["base"]

        def patch(value, k=k):
            q = d[k].clone()
            q[:, site] = value
            return q

        d["fixed_" + k] = patch(fixed)
        if k.endswith("_target"):
            block = k.split("_")[0]
            replay = d["fixed_" + k].clone()
            replay[:, site] = enter[k] + write[k]
            d["replay_" + block] = replay
            before = d[k][:, site]
            log["rotations"][block] = {
                "norm": rt.length(fixed.double() - before.double()).tolist()
            }
            for label, (v, info) in zip(
                ("rot1", "rot2"),
                rt.rotated_arms(before, fixed, rt.rotations(before)),
                strict=True,
            ):
                d[label + "_" + block] = patch(v)
                log["rotations"][block][label] = info
    check(set(d) == set(p.ARMS), "missing arms")
    log["projection"] = {k: project(v[:, site]) for k, v in d.items()}
    return torch.cat([d[k] for k in p.ARMS])


def gated(layer, b, run, mu, *, factorize=None):
    diag = b["audit"]
    offsets = {v[2] for v in diag["offsets"]}
    check(len(offsets) == 1 and layer.ple is None, "positions")
    lo = next(iter(offsets))
    site = slice(lo, lo + 43)
    c = []

    def mixer(module, args, out):
        _, h, g = out
        c.extend([h[:, site], g[:, site]])

    def value(module, args, out):
        c.append((out[0] if isinstance(out, tuple) else out)[:, site])

    handles = [
        layer.mlp_hyper_connection.register_forward_hook(mixer),
        layer.mlp.register_forward_hook(value),
    ]
    try:
        z = st.forward(layer, run, run["h"])
    finally:
        for handle in handles:
            handle.remove()
    h, g, f = c
    check(
        g.shape[-1] == 4 and h.dtype == f.dtype == g.dtype == torch.bfloat16, "streams"
    )
    if factorize is not None:
        return factorize(z, h, f, g, site, diag, mu)
    return intervene(
        z, h, (f.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2), site, diag, mu
    )


@torch.inference_mode()
def execute(args, module, *, factorize=None):
    out, packed, source, shard = (args[k] for k in ("out", "packed", "source", "shard"))
    path = out / f"part-{shard}.json"
    rules = module.contract()
    check(not path.exists() and preflight.read(out / "rules.json") == rules, "protocol")
    rows = [r for r in module.rows() if r["block"] % 3 == int(shard)]
    lm, head, tok = st.load_trunk(packed)
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    rows, blocks = rt.writer.cross.batches(rows, lm, tok, "test", module=module)
    state = st.batch_state(blocks, ["base"])
    scores = {k: {} for k in module.ARMS}
    raw = p.prior.basis.fit(out.parent / p.prior.fit.NAME)
    check(p.prior.basis.prior.digest(raw) == p.prior.DIGEST, "basis")
    mu = torch.from_numpy(raw[0]).cuda()
    t = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, idx, i)
        if i < 18:
            st.iterate(lm, head, layer, i, blocks, state, "base", None, {})
        else:
            keys = p.EARLY if i == 18 else module.ARMS
            if i == 18:
                runs = [
                    rt.expand(b, h.repeat(len(keys), 1, 1), lm, len(keys))
                    for b, h in zip(blocks, state.pop("base"), strict=True)
                ]
                _, proj, width = rt.writer.scan.module_for(layer)
                backup = proj.weight.clone()
                bank, sizes = matrices(proj.weight, width)
                hook = proj.register_forward_hook(partial(project, bank=bank))
            try:
                for j, (b, run) in enumerate(zip(blocks, runs, strict=True)):
                    z = (
                        gated(layer, b, run, mu, factorize=factorize)
                        if i == 19
                        else st.forward(layer, run, run["h"])
                    )
                    parts = dict(zip(keys, z.chunk(len(keys)), strict=True))
                    check(
                        torch.equal(parts["base"], parts["noop"])
                        and torch.equal(parts["base"], parts["restore"]),
                        "matrix restoration",
                    )
                    if i >= 19:
                        for g in p.BLOCKS:
                            check(
                                torch.equal(parts[g + "_target"], parts["replay_" + g]),
                                "MoE replay",
                            )
                    if i == 19:
                        runs[j] = rt.expand(b, z.cpu(), lm, len(keys))
                    else:
                        run["h"] = z.cpu() if i < 39 else None
                    if i == 39:
                        for k, v in parts.items():
                            scores[k].update(st.decode(lm, head, v, b))
                    del z, parts
            finally:
                if i == 18:
                    hook.remove()
                    check(torch.equal(proj.weight, backup), "model changed")
                    del backup, bank
        st.release(layer)
        if (i + 1) % 5 == 0:
            st.progress(i, t)
    st.check_result(scores, rows)
    full.dump(
        path,
        {
            "rules": lab_plan.digest(rules),
            "rows": lab_plan.digest(rows),
            "scores": scores,
            "columns": width,
            "shape": list(proj.weight.shape),
            "norms": [sizes["one_" + k] for k in p.SETS],
            "groups": sizes,
            "diagnostics": [b["audit"] for b in blocks],
        },
    )
    print("verified", shard, len(rows), flush=True)


def run(module=p, *, factorize=None):
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        execute(rt.base.line.gpu.link.parser(), module, factorize=factorize)


if __name__ == "__main__":
    run()
