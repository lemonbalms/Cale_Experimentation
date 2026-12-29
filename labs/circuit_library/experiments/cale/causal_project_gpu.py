"""Send a frozen opposite-language subspace or leave that change out."""

from contextlib import contextmanager
from functools import partial

import torch

from experiments.cale import causal_factor_gpu as factor
from experiments.cale import causal_gate_gpu as gate
from experiments.cale import causal_link_gpu as link
from experiments.cale import causal_notation_gpu as aligned
from experiments.cale import causal_project as p
from experiments.cale.causal_stats import check


def matched(x, direction, actual):
    """Match per example across all specified sites, after BF16 conversion."""

    def norm(z):
        return z.double().flatten(1).norm(dim=1)

    need = norm(actual.double() - x.double())
    length = norm(direction)
    check(((length > 0) | (need == 0)).all(), "no control direction")
    unit = direction.double() / length.clamp_min(1e-20)[:, None, None]
    lo, hi = torch.zeros_like(need), 2 * need
    best = x
    error = torch.where(need > 0, 1.0, 0.0).double()
    for _ in range(15):
        mid = (lo + hi) * 0.5
        cand = (x.double() + mid[:, None, None] * unit).to(x.dtype)
        found = norm(cand.double() - x.double())
        e = (found - need).abs() / need.clamp_min(1e-20)
        best = torch.where((e < error)[:, None, None], cand, best)
        error = torch.minimum(e, error)
        if error.max() < 0.015:
            break
        lo, hi = torch.where(found < need, mid, lo), torch.where(found >= need, mid, hi)
    check(error.max() < 0.03, "norm mismatch")
    return best, error.tolist()


def context(root, experiment, sites):
    report = p.locked(root)
    langs = {r["id"]: r["lang"] for r in experiment.rows()}
    values = {}
    for g, other in (("ko", "en"), ("en", "ko")):
        basis = torch.tensor(report[other]["basis"], dtype=torch.float64, device="cuda")
        rand = torch.randn(
            (sites, 256),
            generator=torch.Generator().manual_seed(experiment.SEED),
            dtype=torch.float64,
        ).to("cuda")
        rand = rand - (rand @ basis.T) @ basis
        rand = rand / rand.norm(dim=1, keepdim=True)
        check((rand @ basis.T).abs().max() < 1e-9, "nonorthogonal random direction")
        values[g] = (basis, rand)

    def prepare(mask, b, tok):
        language = {langs[k] for k in b["ids"]}
        check(len(language) == 1, "mixed batches")
        return mask, b, values[language.pop()]

    return prepare


def project(x, other, basis, rand):
    new = x[torch.arange(len(x), device=x.device) ^ 1]
    delta = new.double() - x.double()
    coefficients = delta @ basis.T
    reference = delta.square().sum((1, 2))
    check((reference > 0).all(), "no transfer")
    vals = {"transfer": new}
    diag = {
        "projection": coefficients[:, :, 0].tolist(),
        "errors": {},
        "energy": {},
        "norm": {},
    }
    diag["roundoff"] = []
    for d in p.WIDTHS:
        part = coefficients[..., :d] @ basis[:d]
        rest = delta - part

        def add(change, src=x):
            return (src.double() + change).to(src.dtype)

        edited = add(part)
        vals[f"send{d}"] = edited
        vals[f"rest{d}"] = add(rest)
        diag["energy"][str(d)] = (part.square().sum((1, 2)) / reference).tolist()
        diag["norm"][str(d)] = (
            (edited.double() - x.double()).flatten(1).norm(dim=1).tolist()
        )
        for k, sign in (("plus", 1), ("minus", -1)):
            direction = part.norm(dim=2, keepdim=True) * sign * rand
            vals[k + str(d)], diag["errors"][k + str(d)] = matched(x, direction, edited)
        if d == 1:
            # 'other' has a different reference. Pass the actual delta relative to it.
            vals["other"], diag["errors"]["other"] = matched(
                other, part, other.double() + (edited.double() - x.double())
            )
        total = part + rest
        check(torch.allclose(total, delta, rtol=0, atol=1e-12), "decomposition drift")
        raw = x.double() + total
        tiny = raw.abs() <= 32 * torch.finfo(torch.float64).eps * (
            x.double().abs() + part.abs() + rest.abs()
        )
        diag["roundoff"].append(int((tiny & (raw != 0)).sum()))
        recovered = raw.masked_fill(tiny, 0).to(x.dtype)
        check(torch.equal(recovered, new), "donor not recovered")
        vals["restore"] = recovered
    return vals, diag


def aligned_sites(m, start=None):
    if not (m.sum(1) == 2).all():
        return False
    if start is None:
        return (m == m[0]).all()
    offsets = m.nonzero()[:, 1].view(len(m), 2) - start[:, None]
    return (offsets == offsets[0]).all()


def route(z, ctx, log, experiment, operation, *, relative=False):
    mask, b, params = ctx
    n, t = mask.shape
    data = link.parts(z, n, t, experiment.ARMS)
    src = data["base"]
    check(
        src.shape[-1] == 4096 and all(torch.equal(a, src) for a in data.values()),
        "unequal inputs",
    )
    pair, other = (b["masks"][s + "_last"] for s in ("pair", "other"))
    check(
        all(aligned_sites(m, b["start"] if relative else None) for m in (pair, other))
        and not (pair & other).any()
        and not ((pair | other) & ~mask).any(),
        "misplaced choices",
    )
    chosen = pair if experiment is p else pair | other

    def at(m):
        return src[..., 3840:][m].reshape(n, -1, 256)

    values, diag = operation(at(chosen), at(other), *params)
    check(set(values) == set(experiment.ARMS) - {"base", "noop"}, "missing conditions")
    log.append(diag | {"ids": b["ids"]})
    for k, v in values.items():
        data[k] = src.clone()
        data[k][..., 3840:][other if k == "other" else chosen] = v.flatten(0, 1)
    return torch.stack(list(data.values())).reshape_as(z)


@contextmanager
def intervene(attn, ctx, sets, *, log, experiment, operation, relative=False):
    check({30, 31}.issubset(sets["set"]), "changed heads")
    called = []

    def hook(module, args):
        called.append(True)
        return (route(args[0], ctx, log, experiment, operation, relative=relative),)

    handle = attn.out_proj.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()
    check(called == [True], "missed output")


def run(experiment=p, operation=project, sites=2):
    args = link.parser()
    log = []
    gate.run(
        **args,
        experiment=experiment,
        intervention=partial(
            intervene, log=log, experiment=experiment, operation=operation
        ),
        prepare_region=context(args["out"].parent, experiment, sites),
        diagnostics=log,
        build_batches=factor.batches,
        launch=aligned.launch,
    )


if __name__ == "__main__":
    run()
