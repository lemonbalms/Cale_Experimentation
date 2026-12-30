"""Remove and isolate a frozen input plane in the layer 38 projection."""

import json

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_hinge as p
from experiments.cale import pivot_ruler_gpu as base
from experiments.cale.causal_stats import check

g = base.g
SL = slice(5 * 128, 6 * 128)


def basis(axes):
    a, b = (torch.tensor(axes[k], dtype=torch.float64) for k in ("JB", "JD"))
    check(
        a.shape == b.shape == (128,)
        and abs(a.norm() - 1) < 1e-9
        and abs(b.norm() - 1) < 1e-9,
        "axes",
    )
    first = a / a.norm()
    second = b - b.dot(first) * first
    check(second.norm() > 1e-6, "span")
    u = torch.stack((first, second / second.norm()), 1)
    check(
        torch.allclose(u.T @ u, torch.eye(2, dtype=u.dtype), atol=1e-12, rtol=0),
        "two axes",
    )
    return u


def geometry(delta):
    z = delta["remove"].flatten().double()
    n = z.norm()
    check(n > 0, "zero displacement")
    out = {}
    for label in ("plus", "minus"):
        other = delta[label].flatten().double()
        m = other.norm()
        check(m > 0, "zero control")
        out[label] = [float(m / n), float(other.dot(z) / (m * n))]
    return out


def changes(w, u):
    orig = w.double()
    sub = (orig @ u) @ u.T
    z = sub.reshape(-1, 2, 128)
    rotated = torch.stack((z[:, 1], -z[:, 0]), 1).reshape_as(orig)
    check(
        torch.allclose(
            (orig - sub) @ u, torch.zeros_like(orig @ u), atol=1e-10, rtol=0
        ),
        "removed plane",
    )
    check(
        torch.allclose(rotated.T @ rotated, sub.T @ sub, atol=1e-10, rtol=1e-9)
        and abs((sub * rotated).sum()) < 1e-8,
        "equal displacement",
    )
    variants = {
        k: x.to(w.dtype)
        for k, x in {
            "native": orig,
            "remove": orig - sub,
            "plus": orig + rotated,
            "minus": orig - rotated,
            "all": orig * 0,
            "only": sub,
        }.items()
    }
    diff = {k: x.double() - orig for k, x in variants.items()}
    stats = {
        "geometry": geometry(diff),
        "changed": {k: int((d != 0).sum()) for k, d in diff.items()},
        "rank": {k: int(torch.linalg.matrix_rank(d)) for k, d in diff.items()},
        "axis_norm": {k: float((v.double() @ u).norm()) for k, v in variants.items()},
        "hashes": {k: g.edit.digest(v) for k, v in variants.items()},
    }
    return variants, stats


def archive(folder, job, weight):
    path = folder / f"projection-{job}.safetensors"
    check(
        not path.exists()
        and weight.shape == (2048, 4096)
        and weight.dtype == torch.bfloat16,
        "block",
    )
    saved = weight[:, SL].detach().cpu().contiguous()
    save_file({"block": saved}, str(path))

    def read():
        w = load_file(str(path))["block"]
        check(w.equal(saved) and w.dtype == saved.dtype, "stored block")
        return w

    return read


def early(layer, t, variants, restore, u):
    op = layer.linear_attn.out_proj
    w = op.weight
    slab = w[:, SL]
    check(slab.equal(variants["native"]), "before")
    h = t["states"]["clean"]
    b = t["b"][0]
    heads = t.pop("heads")
    delta = base.parts(heads[:, 5])[1].cpu()
    grid = layer.mlp.experts
    runs = {}
    native = {}
    controls = {k: {} for k in p.MODES}

    def forward(label, mode, local=False):
        def read(_, args):
            x = args[0]
            check(x.reshape(64, 64, 32, 128)[:, -1].equal(heads), "same read")
            return (g.exchange(x, "h5"),) if mode == "swap" else (x,)

        def write(_, args, out):
            shape = out.shape
            out = out.reshape(64, 64, 2048)
            if local:
                z = native[mode].clone()
                z[:, -1] = out[:, -1]
                return z.reshape(shape)
            if label == "native":
                native[mode] = out.clone()
            elif label in ("remove", "plus", "minus"):
                controls[mode][label] = out[:, -1].float() - native[mode][:, -1].float()
            return out.reshape(shape)

        with op.register_forward_pre_hook(read), op.register_forward_hook(write):
            return g.st.forward(layer, b, h)

    try:
        for label in p.EDITS:
            slab.copy_(variants[label])
            check(slab.equal(variants[label]), "applied")
            layer.mlp.experts = base.cube.prior.ReusePrefix(grid)
            clean = forward(label, "clean")
            swap = forward(label, "swap")
            check(clean[:, :-1].equal(swap[:, :-1]), "same prefix")
            if label == "native":
                check(clean.roll(17, 0).cpu().equal(t["roll"]), "rotation")
            if label == "all":
                check(clean.equal(swap), "null swap")
            runs[label] = (clean.cpu(), swap[:, -1].cpu())
            if label == "remove":
                layer.mlp.experts = base.cube.prior.ReusePrefix(grid)
                for mode, target in (("clean", clean), ("swap", swap)):
                    local = forward(label, mode, True)
                    check(
                        local[:, -1].equal(target[:, -1])
                        and local[:, :-1].cpu().equal(runs["native"][0][:, :-1]),
                        "position-specific replay",
                    )
        slab.copy_(restore())
        base.verify(layer)
        layer.mlp.experts = grid
        undo = forward("undo", "clean").cpu()
        check(undo.equal(runs["native"][0]), "restored states")
        runs["undo"] = (undo, None)
    finally:
        layer.mlp.experts = grid
        slab.copy_(variants["native"])
    t.pop("states")
    t.pop("z")
    t["runs"] = runs
    t["record"] = {
        "geometry": {k: geometry(v) for k, v in controls.items()},
        "projection": torch.stack(
            [(delta**2).sum(1), ((delta @ u) ** 2).sum(1)], 1
        ).tolist(),
    }


def late(layer, lm, head, t):
    check(layer.ple is None, "decoder")
    grid = layer.mlp.experts
    b = t["b"][0]
    rolled = g.st.forward(layer, t["b"][1], t.pop("roll"))
    runs = t.pop("runs")
    scores = {}

    def logits(h):
        x = h[torch.arange(len(h), device=h.device), b["last"]]
        return head(lm.hyper_connection_mixer(x[:, None]))

    try:
        for scope in p.SCOPES:
            if scope == "last":
                layer.mlp.experts = base.cube.prior.ReusePrefix(grid)
            for label in p.EDITS:
                if scope == "full":
                    layer.mlp.experts = base.cube.prior.ReusePrefix(grid)
                h, tail = runs[label]
                x = (runs["native"][0] if scope == "last" else h).to("cuda")
                for mode in p.MODES:
                    x[:, -1] = h[:, -1] if mode == "clean" else tail
                    y = g.st.forward(layer, b, x)
                    key = scope + "." + label + "." + mode
                    scores[key] = g.base.output(lm, head, y, b)
                    if key == "full.native.clean":
                        native = y
                        check(y.roll(17, 0).equal(rolled), "permuted 39")
                        other = g.base.output(lm, head, rolled, t["b"][1])
                        check(
                            all(
                                v[-17:] + v[:-17] == other[k]
                                for k, v in scores[key].items()
                            ),
                            "permuted output",
                        )
                    if scope == "last":
                        check(y[:, :-1].equal(native[:, :-1]), "prefix 39")
                        if label == "native":
                            check(
                                scores[key] == scores["full.native." + mode],
                                "native replica",
                            )
                if label == "all":
                    check(
                        scores[scope + ".all.clean"] == scores[scope + ".all.swap"],
                        "masked output",
                    )
        layer.mlp.experts = grid
        undo = g.st.forward(layer, b, runs["undo"][0])
        check(
            undo.equal(native)
            and logits(undo).equal(logits(native))
            and g.base.output(lm, head, undo, b) == scores["full.native.clean"],
            "restore 39",
        )
        t["out"] = {**t.pop("record"), "scores": scores}
    finally:
        layer.mlp.experts = grid


def run(dest, packed, source, folder, job):
    path = dest / f"hinge-{job}.json"
    ref = p.ROOT / "pivot-ruler.json"
    check(
        dest.name == "pivot-404"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-hinge-inputs.json") == p.spec()
        and g.port.capture.file_hash(ref) == p.PRIOR,
        "sealed reference",
    )
    u = basis(preflight.read(ref)["axes"])
    counters = [[0, 0, 0] for i in range(38)]
    params = restore = meta = None

    def step(layer, lm, head, i, t):
        nonlocal params, restore, meta
        if i < 38:
            base.fold.step(g, layer, lm, head, i, t, counters)
        elif i == 38:
            if params is None:
                base.verify(layer)
                w = layer.linear_attn.out_proj.weight
                restore = archive(folder, job, w)
                cpu, meta = changes(restore(), u)
                params = {k: v.to(w.device) for k, v in cpu.items()}
            base.cube.prepare(layer, t)
            early(layer, t, params, restore, u)
        else:
            late(layer, lm, head, t)

    out = g.port.compute(
        packed, source, job, step, prompts=lambda tok: base.encode(tok, job, p.pairs())
    )
    check(
        out["weights"]["source38"] == p.prev.prev.prev.OUTPUT
        and len(out["rows"]) == 24,
        "grid",
    )
    out.update(
        spec=p.spec(),
        prior=p.PRIOR,
        parameter=p.prev.prev.prev.INJECTION,
        positions=[21, 27, 23],
        fold=counters,
        patch=meta,
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
