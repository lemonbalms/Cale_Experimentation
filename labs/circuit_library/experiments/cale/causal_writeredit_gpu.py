"""Run counterfactual projection matrices with exact restoration and site replay."""

from functools import partial

import torch
from torch.nn import functional as F

from experiments.cale import causal_crosscue_gpu as cross
from experiments.cale import causal_originscan_gpu as scan
from experiments.cale import causal_writeredit as p
from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check

base = cross.base


def matrices(w, width, selection):
    head = selection["location"][1]
    ids = [head, *selection["controls"]]
    check(
        len(set(ids)) == 3 and min(ids) >= 0 and (max(ids) + 1) * width <= w.shape[1],
        "heads",
    )
    saved = w[:, head * width : (head + 1) * width].clone()
    bank = {}
    norms = []
    for key, k in zip(p.GROUPS, ids, strict=True):
        a = w.clone()
        a[:, k * width : (k + 1) * width] = 0
        bank[key] = a
        norms.append(float((a.double() - w.double()).norm()))
    check(
        all(
            abs(v / u - 1) < 1e-6
            for v, u in zip(norms, selection["norms"], strict=True)
        ),
        "selection mismatch",
    )
    check(all(abs(v / norms[0] - 1) < 0.01 for v in norms), "control size")
    restored = bank["erase"].clone()
    restored[:, head * width : (head + 1) * width] = saved
    check(torch.equal(w, restored), "matrix restore")
    bank["restore"] = restored
    return bank, norms


def project(module, args, out, *, bank):
    check(module.bias is None, "bias")
    count = len(p.ARMS)
    pieces = list(out.chunk(count))
    x = args[0].chunk(count)
    check(all(torch.equal(t, x[0]) for t in x), "different inputs")
    for key, w in bank.items():
        z = F.linear(args[0], w)
        if key == "restore":
            check(torch.equal(out, z), "restored projection")
        j = p.ARMS.index(key)
        pieces[j] = z.chunk(count)[j].clone()
    return torch.cat(pieces)


def mediate(y, diag, mu):
    d = dict(zip(p.ARMS, y.chunk(len(p.ARMS)), strict=True))
    a = d["base"]
    x, at = base.line.positions(diag, y.device, 2, 43)
    for k in p.GROUPS:
        check(
            torch.equal(a, d["via_" + k]) and torch.equal(a, d["cut_" + k]),
            "early site intervention",
        )
        d["via_" + k] = base.put(a, d[k], x, at)
        d["cut_" + k] = base.put(d[k], a, x, at)
    d["replay"] = base.put(d["cut_erase"], d["via_erase"], x, at)
    check(torch.equal(d["replay"], d["erase"]), "site replay")
    diag["projection"] = {
        k: (v[x, at].double().flatten(2) * mu).sum((1, 2)).tolist()
        for k, v in d.items()
    }
    return torch.cat(list(d.values()))


def launch(b, h, lm):
    x = b["x"].repeat(len(p.ARMS), 1)
    return {"x": x, "kw": st.prepare(lm, x)[1], "h": h.repeat(len(p.ARMS), 1, 1)}


@torch.inference_mode()
def execute(args, module):
    out, packed, source, shard = (args[k] for k in ("out", "packed", "source", "shard"))
    path = out / f"part-{shard}.json"
    rules = module.contract()
    check(
        not path.exists()
        and preflight.read(out / "rules.json") == rules
        and p.LAYER <= 19,
        "conditions",
    )
    rows = [r for r in module.rows() if r["block"] % 3 == int(shard)]
    lm, head, tok = st.load_trunk(packed)
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    rows, blocks = cross.batches(rows, lm, tok, "test", module=module)
    state = st.batch_state(blocks, ["base"])
    scores = {k: {} for k in p.ARMS}
    raw = p.prior.basis.fit(out.parent / p.prior.fit.NAME)
    check(p.prior.basis.prior.digest(raw) == p.prior.DIGEST, "basis")
    mu = torch.from_numpy(raw[0]).cuda()
    mu = mu / mu.square().sum()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, idx, i)
        if i < p.LAYER:
            st.iterate(lm, head, layer, i, blocks, state, "base", None, {})
        else:
            hook = None
            if i == p.LAYER:
                arms = [
                    launch(b, h, lm)
                    for b, h in zip(blocks, state.pop("base"), strict=True)
                ]
                _, proj, width = scan.module_for(layer)
                backup = proj.weight.clone()
                bank, norms = matrices(proj.weight, width, p.NOMINEE)
                hook = proj.register_forward_hook(partial(project, bank=bank))
            try:
                for b, run in zip(blocks, arms, strict=True):
                    z = st.forward(layer, run, run["h"])
                    if i == 19:
                        z = mediate(z, b["audit"], mu)
                    parts = dict(zip(p.ARMS, z.chunk(len(p.ARMS)), strict=True))
                    check(
                        torch.equal(parts["base"], parts["noop"])
                        and torch.equal(parts["base"], parts["restore"]),
                        "no-op drift",
                    )
                    if i >= 19:
                        check(
                            torch.equal(parts["replay"], parts["erase"]), "replay drift"
                        )
                    run["h"] = z.cpu() if i < 39 else None
                    if i == 39:
                        for k, v in parts.items():
                            scores[k].update(st.decode(lm, head, v, b))
                    del z, parts
            finally:
                if hook is not None:
                    hook.remove()
                    check(torch.equal(proj.weight, backup), "model changed")
                    del backup, bank
        st.release(layer)
        if (i + 1) % 5 == 0:
            print("layer", i + 1, flush=True)
    st.check_result(scores, rows)
    full.dump(
        path,
        {
            "rules": lab_plan.digest(rules),
            "rows": lab_plan.digest(rows),
            "scores": scores,
            "columns": width,
            "shape": list(proj.weight.shape),
            "norms": norms,
            "diagnostics": [b["audit"] for b in blocks],
        },
    )
    print("verified", shard, len(rows), flush=True)


def run(module=p):
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        execute(base.line.gpu.link.parser(), module)


if __name__ == "__main__":
    run()
