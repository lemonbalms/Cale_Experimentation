"""Intervene after layer 19 and trace that change through layer 21."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from experiments.cale import causal_project_gpu as gpu
from experiments.cale import causal_seam as p
from experiments.cale import causal_segment_gpu as segment
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def batches(rows, lm, tok, phase):
    records = {}
    standard = st.encode

    def encode(tokenizer, row):
        if "pieces" in row:
            return segment.encode(tokenizer, row, standard=standard, records=records)
        return standard(tokenizer, row)

    with patch.object(st, "encode", encode):
        rows, blocks = gpu.factor.batches(rows, lm, tok, phase)
    for j, b in enumerate(blocks):
        ids = b["x"].tolist()
        starts, lasts = b["start"].tolist(), b["last"].tolist()
        left = rows[j * 8]["left"]
        for i, z in enumerate(ids):
            d = i ^ 2
            a, c = starts[i], starts[d]
            check(
                (a == c or (left and i < 4 and abs(a - c) == 1))
                and z[a - 31 : lasts[i] + 1] == ids[d][c - 31 : lasts[d] + 1]
                and z[:23] == ids[d][:23]
                and z[23 : a - 31] != ids[d][23 : c - 31]
                and tok.decode([z[a - 31]]) == tok.decode([z[a - 1]]) == " "
                and tok.decode([z[a - 30]]) == str(i % 2 + 1),
                "common token misalignment",
            )
        b["seam"] = {
            "ids": b["ids"],
            "starts": starts,
            "lasts": lasts,
            "synthetic": [records[k] for k in b["ids"][4:]],
        }
    return rows, blocks


def swap(h, starts, lo, hi):
    """Inclusive endpoints relative to the first option number."""
    idx = torch.arange(len(h), device=h.device)
    x = idx[:, None]
    at = starts[:, None] + torch.arange(lo, hi + 1, device=h.device)
    a = h[x, at]
    z = h.clone()
    z[x, at] = a[idx ^ 2]
    return z, x, at


def controls(h, changed, x, at):
    a = h[x, at]
    original = a.float().flatten(2)
    delta = changed[x, at].float().flatten(2) - original
    trial = (original + delta.roll(257, 2)).to(h.dtype)
    expected = delta.flatten(1).norm(dim=1)
    actual = (trial.float() - original).flatten(1).norm(dim=1)
    errors = (actual / expected - 1).abs()
    check((expected > 0).all() and errors.max() < 0.03, "rotated norm mismatch")
    z = h.clone()
    z[x, at] = trial.view_as(a)
    return z, errors.tolist()


def variants(h, starts, lasts, diag):
    check(((lasts - starts) == (lasts - starts)[0]).all(), "inconsistent tail")
    out = {
        "base": h,
        "noop": h,
        "tail": swap(h, starts, 0, int((lasts - starts)[0]))[0],
    }
    for site, (lo, hi) in zip(p.SITES, ((-31, -31), (-1, -1), (-31, -1)), strict=True):
        edited, x, at = swap(h, starts, lo, hi)
        ctrl, errors = controls(h, edited, x, at)
        diag[site + "_error"] = errors
        for key in ("send", "hold", "restore"):
            out[site + "_" + key] = edited
        out[site + "_control"] = ctrl
        out[site + "_via"] = h
    return torch.cat([out[k] for k in p.ARMS])


def launch(h, b, lm, names):
    check(names == p.ARMS, "unregistered intervention")
    x = b["x"].repeat(len(names), 1)
    starts, lasts = b["start"], b["last"]
    pos = torch.arange(x.shape[1], device=x.device)[None, :]
    return {
        "x": x,
        "kw": st.prepare(lm, x)[1],
        "h": variants(h, starts.cpu(), lasts.cpu(), b["seam"]),
        "mask": (pos >= starts[:, None]) & (pos <= lasts[:, None]),
    }


def mediate(z, mask, sites, u, diag):
    data = gpu.link.parts(z, *mask.shape, p.ARMS)
    base = data["base"]
    check(
        base.shape[-1] == 4096
        and (sites.sum(1) == 4).all()
        and not (sites & ~mask).any(),
        "bad sites",
    )

    def read(v):
        return v[..., 3840:][sites].view(8, 4, 256).double()

    def insert(v, new):
        y = v.clone()
        y[..., 3840:][sites] = new.flatten(0, 1).to(y.dtype)
        return y

    original = read(base)
    diag["base"] = (original @ u).tolist()
    for s in p.SITES:
        name = s + "_"
        edited = data[name + "send"]
        check(
            torch.equal(edited, data[name + "hold"])
            and torch.equal(edited, data[name + "restore"])
            and torch.equal(base, data[name + "via"]),
            "mediation input drift",
        )
        raw = read(edited)
        delta = raw - original
        projection = delta @ u
        axis = projection[..., None] * u
        residual = delta - axis
        diag[s + "_change"] = projection.tolist()
        data[name + "hold"] = insert(edited, original + residual)
        data[name + "via"] = insert(base, original + axis)
        rebuilt = original + (residual + axis)
        tiny = rebuilt.abs() <= 32 * torch.finfo(torch.float64).eps * (
            original.abs() + residual.abs() + axis.abs()
        )
        restored = insert(edited, rebuilt.masked_fill(tiny, 0))
        check(torch.equal(restored, edited), "failed axis restoration")
        data[name + "restore"] = restored
    return torch.stack(list(data.values())).reshape_as(z)


@contextmanager
def intervene(attn, ctx, sets):
    mask, b, (basis, _) = ctx
    check({30, 31}.issubset(sets["set"]), "wrong heads")
    called = []

    def hook(module, args):
        sites = b["masks"]["pair_last"] | b["masks"]["other_last"]
        called.append(True)
        return (mediate(args[0], mask, sites, basis[0], b["seam"]),)

    handle = attn.out_proj.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()
    check(called == [True], "missing hook")


def run(args):
    log = []
    context = gpu.context(args["out"].parent, p, 4)

    def prepare(mask, b, tok):
        log.append(b["seam"])
        return context(mask, b, tok)

    gpu.gate.run(
        **args,
        experiment=p,
        prepare_region=prepare,
        intervention=intervene,
        diagnostics=log,
        build_batches=batches,
        launch=launch,
    )


if __name__ == "__main__":
    run(gpu.link.parser())
