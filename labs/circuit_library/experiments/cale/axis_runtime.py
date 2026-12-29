"""Run a counterfactual branch at L18, then expand its L19 interventions once."""

import time
from functools import partial

import torch

from experiments.cale import causal_writeredit_gpu as writer
from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check

base = writer.base


def length(x):
    return x.flatten(1).double().norm(dim=1)


def dot(a, b):
    return (a.double() * b.double()).sum((1, 2))


def rotations(x):
    """Permute activations within each token and each exact background magnitude."""
    v, idx = x.abs().float().sort(dim=-1, stable=True)
    pos = torch.arange(x.shape[-1], device=x.device).expand_as(idx)
    lo = torch.where(v != v.roll(1, -1), pos, 0).cummax(-1).values
    hi = (
        torch.where(v != v.roll(-1, -1), pos, x.shape[-1] - 1)
        .flip(-1)
        .cummin(-1)
        .values.flip(-1)
    )
    size = hi - lo + 1
    step = (size // 3).clamp_min(1)
    indices = []
    for shift in (step, -step):
        src = idx.gather(-1, lo + (pos - lo + shift) % size)
        indices.append(torch.empty_like(idx).scatter_(-1, idx, src))
    return indices


def rotate(x, y, index):
    # The receiver's sign is restored after the same transformation on the donor.
    v = y.gather(-1, index)
    return torch.where(x.signbit() != x.signbit().gather(-1, index), -v, v)


def rotated_arms(x, y, indices):
    d = y.double() - x.double()
    n = length(d)
    arms = []
    for index in indices:
        z = rotate(x, y, index)
        delta = z.double() - x.double()
        error = (length(delta) - n).abs() / n.clamp_min(1e-30)
        check((error <= 1e-9).all(), "rotation size")
        cos = dot(delta, d) / n.square().clamp_min(1e-30)
        same = length(
            torch.where(index == torch.arange(x.shape[-1], device=x.device), d, 0)
        )
        arms.append(
            (
                z,
                {
                    "error": error.tolist(),
                    "cos": cos.tolist(),
                    "fixed": (same / n.clamp_min(1e-30)).square().tolist(),
                },
            )
        )
    return arms


def expand(b, h, lm, count):
    seq = b["x"].repeat(count, 1)
    return {"x": seq, "kw": st.prepare(lm, seq)[1], "h": h}


@torch.inference_mode()
def execute(args, module, design, change, *, layer19=None):
    out, packed, source, shard = (args[k] for k in ("out", "packed", "source", "shard"))
    path = out / f"part-{shard}.json"
    rules = module.contract()
    check(
        not path.exists() and preflight.read(out / "rules.json") == rules,
        "wrong conditions",
    )
    rows = [r for r in module.rows() if r["block"] % 3 == int(shard)]
    lm, head, tok = st.load_trunk(packed)
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    rows, blocks = writer.cross.batches(rows, lm, tok, "test", module=module)
    state = st.batch_state(blocks, ["base"])
    scores = {k: {} for k in design.ARMS}
    raw = writer.p.prior.basis.fit(out.parent / writer.p.prior.fit.NAME)
    check(
        writer.p.prior.basis.prior.digest(raw) == writer.p.prior.DIGEST, "changed basis"
    )
    mu = torch.from_numpy(raw[0]).cuda()
    t = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, idx, i)
        if i < 18:
            st.iterate(lm, head, layer, i, blocks, state, "base", None, {})
        else:
            hook = None
            if i == 18:
                runs = [
                    writer.launch(b, h, lm)
                    for b, h in zip(blocks, state.pop("base"), strict=True)
                ]
                _, proj, width = writer.scan.module_for(layer)
                backup = proj.weight.clone()
                bank, norms = writer.matrices(proj.weight, width, writer.p.NOMINEE)
                hook = proj.register_forward_hook(partial(writer.project, bank=bank))
            try:
                for j, (b, run) in enumerate(zip(blocks, runs, strict=True)):
                    if i == 19 and layer19 is not None:
                        z = layer19(layer, b, run, mu)
                    else:
                        z = st.forward(layer, run, run["h"])
                    if i == 19:
                        z = change(z, b["audit"], mu)
                    keys = design.ARMS if i >= 19 else writer.p.ARMS
                    a = dict(zip(keys, z.chunk(len(keys)), strict=True))
                    check(
                        torch.equal(a["base"], a["noop"])
                        and torch.equal(a["base"], a["restore"]),
                        "matrix restore",
                    )
                    if i >= 19:
                        check(torch.equal(a["replay"], a["erase"]), "change restore")
                    if i == 19:
                        runs[j] = expand(b, z.cpu(), lm, len(keys))
                    else:
                        run["h"] = z.cpu() if i < 39 else None
                    if i == 39:
                        for k, v in a.items():
                            scores[k].update(st.decode(lm, head, v, b))
                    del a, z
            finally:
                if hook is not None:
                    hook.remove()
                    check(torch.equal(proj.weight, backup), "checkpoint modified")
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
            "norms": norms,
            "diagnostics": [b["audit"] for b in blocks],
        },
    )
    print("verified", shard, len(rows), flush=True)


def run(module, design, change, **kwargs):
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        execute(base.line.gpu.link.parser(), module, design, change, **kwargs)
