"""Measure native signed residual increments and head output columns, layer by layer."""

from contextlib import contextmanager

import torch

from experiments.cale import causal_conduit_gpu as base
from experiments.cale import causal_gridfit_gpu as fit
from experiments.cale import causal_originscan as p
from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def projection(x, mu):
    v = (x[4:].double() - x[:4].double()) * mu
    return torch.stack((v[:, :19].sum((1, 2)), v[:, 19:].sum((1, 2))), dim=1)


def heads(x, gates, mu, w, width):
    # Contract the dual vector through the gate and matrix, without changing any weight.
    expanded = mu.unflatten(-1, (4, w.shape[0]))
    target = (expanded * gates.double().unsqueeze(-1)).sum(-2)
    per_token = (target @ w) * x.double()
    y = per_token.unflatten(-1, (-1, width)).sum(-1)
    return (y[4:] - y[:4]).sum(1)


def module_for(layer):
    a = base.attention(layer)
    if layer.layer_type == "linear_attention":
        return a, a.out_proj, a.head_v_dim
    return a, a.o_proj, a.head_dim


@contextmanager
def trace(layer, site, c):
    def mixer(module, args, out):
        _, a, w = out
        check(
            a.shape[-1] == 8192
            and w.shape[-1] == 4
            and a.dtype == w.dtype == torch.bfloat16,
            "streams",
        )
        c.extend((a[:, site], w[:, site]))

    def head(module, args, out):
        c.append(args[0][:, site])

    def value(module, args, out):
        c.append((out[0] if isinstance(out, tuple) else out)[:, site])

    attn, proj, _ = module_for(layer)
    hs = [
        layer.attn_hyper_connection.register_forward_hook(mixer),
        proj.register_forward_hook(head),
        attn.register_forward_hook(value),
        layer.mlp_hyper_connection.register_forward_hook(mixer),
        layer.mlp.register_forward_hook(value),
    ]
    try:
        yield
    finally:
        for h in hs:
            h.remove()


def applied(x, g):
    return (x.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)


def observe(layer, b, h, mu, w, width):
    lo = b["audit"]["offsets"][0][2]
    check(all(x[2] == lo for x in b["audit"]["offsets"]), "offsets")
    site = slice(lo, lo + 43)
    c = []
    with trace(layer, site, c):
        next_state = st.forward(layer, b, h)
    before, g, x, attn, intermediate, gm, moe = c
    end = next_state[:, site]
    check(
        torch.equal(before + applied(attn, g), intermediate)
        and torch.equal(intermediate + applied(moe, gm), end),
        "post-write mismatch",
    )
    parts = torch.stack(
        [
            projection(y, mu)
            for y in (h[:, site].to(mu.device), before, intermediate, end)
        ]
    )
    by_head = heads(x, g, mu, w, width)
    write = (parts[2] - parts[1]).sum(-1)
    rec = {
        "states": parts.tolist(),
        "heads": by_head.tolist(),
        "rounding": (write - by_head.sum(1)).tolist(),
    }
    return next_state.cpu(), rec


@torch.inference_mode()
def run(module=p):
    torch.set_num_threads(2)
    args = base.line.gpu.link.parser()
    out, packed, source, shard = (args[k] for k in ("out", "packed", "source", "shard"))
    path = out / f"part-{shard}.json"
    rules = module.contract()
    check(
        not path.exists() and preflight.read(out / "rules.json") == rules, "conditions"
    )
    rows = [r for r in module.rows() if r["block"] % 3 == int(shard)]
    lm, _, tok = st.load_trunk(packed)
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    rows, blocks = fit.cue.batches(rows, lm, tok, "fit", 8)
    expected = fit.verify(tok, module.SEED)
    for b in blocks:
        check(b["x"].tolist() == [expected[k] for k in b["ids"]], "token mismatch")
    raw = p.prior.basis.fit(out.parent / p.prior.fit.NAME)
    check(p.prior.basis.prior.digest(raw) == p.prior.DIGEST, "basis")
    mu = torch.from_numpy(raw[0]).cuda()
    mu = mu / mu.square().sum()
    state = st.batch_state(blocks, ["base"])["base"]
    layers = []
    for i, layer in enumerate(lm.layers):
        if i == 20:
            break
        layer.mlp.experts = st.raw_experts(source, idx, i)
        _, proj, width = module_for(layer)
        check(proj.bias is None and width in (128, 256), "output layout")
        w = proj.weight.detach().double()
        norms = w.unflatten(1, (-1, width)).square().sum((0, 2)).sqrt().tolist()
        logs = []
        for j, b in enumerate(blocks):
            state[j], rec = observe(layer, b, state[j], mu, w, width)
            logs.append(rec)
        layers.append(
            {
                "layer": i,
                "kind": layer.layer_type,
                "width": width,
                "norms": norms,
                "pairs": logs,
            }
        )
        st.release(layer)
        print("layer", i + 1, "heads", len(norms), flush=True)
    full.dump(
        path,
        {
            "rules": lab_plan.digest(rules),
            "tokens": module.RULES["tokens"],
            "rows": lab_plan.digest(rows),
            "used": [k for b in blocks for k in b["ids"]],
            "layers": layers,
        },
    )
    print("verified", shard, len(rows), flush=True)


if __name__ == "__main__":
    run()
