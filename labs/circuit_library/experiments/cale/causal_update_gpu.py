"""Audit the scan against a sequential model before changing key roles separately."""

from functools import partial

import torch

from experiments.cale import causal_gate_gpu as runner
from experiments.cale import causal_link_gpu as link
from experiments.cale import causal_notation_gpu as aligned
from experiments.cale import causal_recurrence as recurrence
from experiments.cale import causal_update as p
from experiments.cale import causal_write_gpu as write
from experiments.cale.causal_stats import check


def split(x, arms=p.ARMS):
    return dict(zip(arms, x.chunk(len(arms)), strict=True))


def compare(scan, context, q, k, v, *, g, beta, log, **kw):
    mask, _ = context
    check(
        kw["use_qk_l2norm_in_kernel"] and kw.get("initial_state") is None,
        "unknown scan semantics",
    )
    result, state = scan(q, k, v, g=g, beta=beta, **kw)
    y = split(result)
    ks = split(k)
    check(
        k.shape[2:] == (16, 128) and result.shape[2:] == (32, 128), "wrong scan layout"
    )
    trials = recurrence.combinations(
        split(q)["base"][:, :, 15],
        ks["base"][:, :, 15],
        ks["native"][:, :, 15],
        split(v)["base"][:, :, 30:],
        split(g)["base"][:, :, 30:],
        split(beta)["base"][:, :, 30:],
    )
    errors = {}
    for name, ref in (("original", "base"), ("changed", "native")):
        actual = y[ref][:, :, 30:][mask].float()
        diff = (trials[name][mask] - actual).norm() / actual.norm()
        check(torch.isfinite(diff) and diff < 0.01, "sequential reconstruction error")
        errors[name] = float(diff)
    log.append(errors)
    fixed = []
    for name, base in y.items():
        if name in trials:
            base = base.clone()
            base[:, :, 30:] = trials[name].to(result.dtype)
        fixed.append(base)
    return torch.cat(fixed), state


def exchange(z, context, sets, site, *, arms=p.ARMS):
    mask, start = context
    n, t = mask.shape
    data = link.parts(z, n, t, arms)
    src = data["base"]
    if site == "in":
        data["native"] = aligned.swap_space(
            src, start, torch.arange(n, device=z.device) ^ 1
        )
    elif site == "k":
        at = torch.arange(t, device=z.device)[None, :] == start[:, None]
        select = at[..., None] & (torch.arange(2048, device=z.device) >= 15 * 128)
        data["native"] = torch.where(select, data["native"], src)
    elif site == "out":
        check({30, 31}.issubset(sets["set"]), "missing heads")
        idx = torch.arange(4096, device=z.device) // 128
        keep = mask[..., None] & (idx >= 30)
        first = (
            keep
            & (torch.arange(t, device=z.device)[None, :] == start[:, None])[..., None]
        )
        later = keep & ~first
        native = data["native"]
        for name in ("original", "changed", "estimate", "direction", "native"):
            data[name] = torch.where(keep, data[name], src)
        data["first"] = torch.where(first, native, src)
        data["later"] = torch.where(later, native, src)
        data["restore"] = torch.where(first, data["first"], data["later"])
        for h in (30, 31):
            data[f"head{h}"] = torch.where(keep & (idx == h), native, src)
        check(torch.equal(data["restore"], data["native"]), "failed output recovery")
    else:
        data["native"] = src
    return torch.stack(list(data.values())).reshape_as(z)


if __name__ == "__main__":
    log = []
    runner.run(
        **link.parser(),
        experiment=p,
        intervention=partial(
            write.intervention, exchange=exchange, operator=partial(compare, log=log)
        ),
        prepare_region=lambda mask, b, tok: (mask, b["start"]),
        diagnostics=log,
        build_batches=partial(aligned.batches, forms=p.FORMS),
        launch=aligned.launch,
    )
