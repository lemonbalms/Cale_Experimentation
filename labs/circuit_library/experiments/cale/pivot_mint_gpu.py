"""Run true all-token edits at 38 and compare live, local and isolated readout."""

import json
from contextlib import contextmanager

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_arrow_gpu as arrow
from experiments.cale import pivot_aspen_gpu as vocab
from experiments.cale import pivot_larch_gpu as final
from experiments.cale import pivot_lattice_gpu as lattice
from experiments.cale import pivot_mint as p
from experiments.cale import pivot_thyme_gpu as g
from experiments.cale.causal_stats import check

st = g.port.st
digest = g.base.g.edit.digest


def columns(head):
    return slice(head * 128, (head + 1) * 128)


def blocks(weight, u):
    w = weight.double()
    proj = (w @ u)[:, None] * u
    paired = w.unflatten(0, (-1, 2))
    rot = torch.stack([paired[:, 1], -paired[:, 0]], 1).flatten(0, 1)
    check(
        torch.allclose(proj @ u, w @ u, atol=1e-10, rtol=0)
        and torch.allclose(rot.T @ rot, w.T @ w, atol=1e-9, rtol=1e-10),
        "matrix construction",
    )
    return {
        k: v.to(weight.dtype)
        for k, v in {
            "drop": w - proj,
            "keep": proj,
            "matrix.plus": w + rot,
            "matrix.minus": w - rot,
        }.items()
    }


def gram(a, b, c):
    vec = torch.stack([x.flatten() for x in (a, b, c)]).double()
    return (vec @ vec.T).tolist()


def save(folder, job, w):
    path = folder / f"blocks-{job}.safetensors"
    check(
        not path.exists() and w.shape == (2048, 4096) and w.dtype == torch.bfloat16,
        "shape",
    )
    orig = {str(j): w[:, columns(j)].cpu().contiguous() for j in (4, 5, 6)}
    save_file(orig, str(path))

    def restore():
        disk = load_file(str(path))
        for j, block in orig.items():
            check(block.equal(disk[j]) and disk[j].dtype == w.dtype, "disk restore")
            w[:, columns(int(j))].copy_(disk[j])

    return orig, restore


def configure(op, folder, job):
    w = op.weight
    originals, restore = save(folder, job, w)
    u = arrow.directions(p.ROOT)[0]
    src = originals["5"]
    patches = blocks(src, u)
    mat = gram(
        -src.double(),
        *(patches["matrix." + t].double() - src.double() for t in p.TURNS),
    )
    meta = {
        "originals": {k: digest(v) for k, v in originals.items()},
        "patches": {k: digest(v) for k, v in patches.items()},
        "ranks": {
            k: int(
                torch.linalg.matrix_rank(
                    v.double() - (src.double() if k == "drop" else 0)
                )
            )
            for k, v in patches.items()
        },
        "axis": [
            float((v.double() @ u).norm())
            for v in (src, patches["drop"], patches["keep"])
        ],
        "matrix": mat,
    }
    bank = {k: v.to(w.device) for k, v in {**originals, **patches}.items()}
    return bank, restore, meta


@contextmanager
def folded(layer, audit):
    grid = layer.mlp.experts
    fold = g.base.fold.Fold(grid, audit=audit)
    layer.mlp.experts = fold
    try:
        yield fold
        check(fold.calls == 1, "fold count")
    finally:
        layer.mlp.experts = grid


@contextmanager
def screen(layer, t, depth, vector):
    """Measure each head before output rounding. Save the residual as a 33rd term."""
    capture = {}

    def gains(_, args, y):
        if "g" not in capture:
            capture["start"] = y[1][:, -1].double()
            capture["g"] = y[2][:, -1].double()

    def parts(op, args):
        if "x" not in capture:
            capture["x"] = args[0].reshape(64, 64, 32, 128)[:, -1].double()

    def post(_, args):
        if "after" not in capture:
            capture["after"] = args[0][:, -1].double()

    proj = layer.linear_attn.out_proj
    with (
        layer.attn_hyper_connection.register_forward_hook(gains),
        proj.register_forward_pre_hook(parts),
        layer.mlp_hyper_connection.register_forward_pre_hook(post),
    ):
        yield
    w = proj.weight.double().unflatten(1, (32, 128))
    axis = g.prior.g.axis(vector)
    heads = torch.einsum("bhj,ihj->bhi", capture["x"], w)
    coef = capture["g"]
    seen = capture["after"] - capture["start"]
    p02 = ((heads @ axis.reshape(4, -1).T) * coef[:, None, :]).sum(-1, keepdim=True)
    third = heads * coef[:, None, 3:4]

    def complete(pieces, actual):
        paired = pieces[::2] - pieces[1::2]
        mismatch = actual[::2] - actual[1::2] - paired.sum(1)
        return torch.cat([paired, mismatch[:, None]], 1).cpu()

    t.setdefault("screen", {})[str(depth)] = (
        complete(p02, (seen @ axis)[:, None]),
        complete(third, seen[:, 6144:]),
    )


def shares(banks, native, axis):
    a = native[::2].double() - native[1::2].double()
    targets = [(a @ axis)[:, None], a[:, 6144:]]
    result = {}
    for depth, terms in banks.items():
        result[depth] = []
        for parts, target in zip(terms, targets, strict=True):
            dots = (parts.to(target.device) * target[:, None]).sum(2)
            result[depth].append(
                torch.cat([target.square().sum(1, keepdim=True), dots], 1).tolist()
            )
    return result


def dose(a, b, c, masks):
    result = []
    for mask in masks:
        result.append(
            [
                gram(*(x[mask, :-1] for x in (a, b, c))),
                gram(*(x[mask, -1] for x in (a, b, c))),
            ]
        )
    return result


def early(layer, t, n, params, restore, vector, pair):
    op = layer.linear_attn.out_proj
    weight = op.weight
    src = t["states"].pop("clean")
    batch = t["b"][0]
    masks = g.groups(t, pair, weight.device)
    raw = {}
    runs = {}
    calls = []
    controls = {}

    def run(tag, forced=None):
        def observe(_, args, out):
            value = out.reshape(64, 64, 2048)
            if forced is not None:
                check(value.equal(raw["ref"]), "same projection before rotation")
                value = forced
            if tag == "undo":
                check(value.equal(raw["ref"]), "projection recovery")
            else:
                raw[tag] = value.clone()
            return value.reshape_as(out)

        with (
            folded(layer, (n + len(calls)) % 16 == 0) as fold,
            op.register_forward_hook(observe),
        ):
            y = st.forward(layer, batch, src)
            calls.append([fold.reference, fold.fallback])
            runs[tag] = y.cpu()
        return y

    g.base.verify(layer)
    with screen(layer, t, 38, vector):
        clean = run("ref")
    rolled = st.forward(layer, t["b"][1], t.pop("roll"))
    check(clean.roll(17, 0).equal(rolled), "38 permutation")
    t["roll"] = rolled.cpu()
    del clean, rolled
    try:
        for name, h in p.SITES.items():
            slab = weight[:, columns(h)]
            if name.startswith("h"):
                slab.zero_()
                check(not slab.any(), "complete deletion")
            else:
                slab.copy_(params[name])
                check(slab.equal(params[name]), "axis edit")
            run(name)
            slab.copy_(params[str(h)])
            base = raw[p.BASE[name]]
            for side, x in lattice.rotate(base, raw[name]).items():
                run(name + "." + side, x)
            changes = [
                raw[k].float() - base.float()
                for k in (name, name + ".plus", name + ".minus")
            ]
            controls[name] = dose(*changes, masks)
            del raw[name + ".plus"], raw[name + ".minus"], changes
            if name not in ("h5",):
                del raw[name]
        for turn in p.TURNS:
            key = "matrix." + turn
            weight[:, columns(5)].copy_(params[key])
            check(weight[:, columns(5)].equal(params[key]), "rotated matrix")
            run(key)
        controls["matrix"] = dose(
            *(
                raw[k].float() - raw["ref"].float()
                for k in ("h5", "matrix.plus", "matrix.minus")
            ),
            masks,
        )
    finally:
        restore()
    g.base.verify(layer)
    run("undo")
    check(
        runs["undo"].equal(runs["ref"]) and tuple(runs) == (*p.MODES, "undo"),
        "full native restore",
    )
    t.update(runs=runs, controls=controls, calls=calls)


def late(layer, lm, head, t, n, vector):
    batch = t["b"][0]
    device = head.weight.device
    first = batch["x"][:, 40].to(device).long()

    def logits(x):
        return vocab.raw(head, lm.hyper_connection_mixer(x[:, None])[:, 0])

    runs = t.pop("runs")
    src = runs["ref"]
    x = src[:, -1].to(device)
    base = g.old.split(x, vector)
    screen_data = shares(t.pop("screen"), x, g.prior.g.axis(vector))
    scores = {}
    movements = {}
    grid = layer.mlp.experts
    native, record = final.capture(layer, batch, src)
    ref = logits(native[:, -1])
    rolled = st.forward(layer, t["b"][1], t.pop("roll"))
    check(
        native.roll(17, 0).equal(rolled)
        and logits(rolled[:, -1]).equal(ref.roll(17, 0)),
        "39 permutation",
    )
    del rolled
    calls = []
    reuse = g.base.cube.prior.ReusePrefix(grid)
    for j, mode in enumerate(p.MODES):
        h = runs[mode]
        y = h[:, -1].to(device)
        parts = g.old.split(y, vector)

        def signal(old, new):
            a = old[::2]
            diff = (new - old)[::2]
            return torch.stack(
                [a.square().sum(1), (a * diff).sum(1), diff.square().sum(1)], 1
            )

        movements[mode] = torch.stack(
            [signal(a, b) for a, b in zip(base, parts, strict=True)], 1
        ).tolist()

        def shift(a, b):
            return (x.double() + a + b).to(x.dtype)

        def carry(value):
            return value + record["attention"] + record["write"]

        with folded(layer, (n + j) % 16 == 0) as fold:
            live = st.forward(layer, batch, h)
            calls.append([fold.reference, fold.fallback])
        both = shift(*parts)
        try:
            layer.mlp.experts = reuse
            local = src.clone()
            local[:, -1] = y.cpu()
            local_y = st.forward(layer, batch, local)
            local[:, -1] = both.cpu()
            joint, joint_ref = final.capture(layer, batch, local, record)
            check(
                local_y[:, :-1].equal(native[:, :-1])
                and joint[:, :-1].equal(native[:, :-1]),
                "fixed prefix",
            )
            check(
                carry(both).equal(joint_ref["z"] + record["write"]), "39 frozen readout"
            )
            if mode == "ref":
                check(native.equal(live) and native.equal(local_y), "full reference")
        finally:
            layer.mlp.experts = grid
        row = {
            "live": live[:, -1],
            "local": local_y[:, -1],
            "P": carry(shift(parts[0], base[1])),
            "T": carry(shift(base[0], parts[1])),
            "PT": carry(both),
            "joint": joint[:, -1],
        }
        check(tuple(row) == p.ROUTES, "recipient inventory")
        scores[mode] = {k: vocab.pack(logits(z), first) for k, z in row.items()}
        if mode == "ref":
            check(
                scores[mode]["P"] == scores[mode]["T"] == scores[mode]["PT"],
                "native transplant",
            )
    undo = st.forward(layer, batch, runs["undo"])
    check(
        undo.equal(native) and logits(undo[:, -1]).equal(ref),
        "all-vocabulary restoration",
    )
    t["out"] = {
        "scores": scores,
        "signals": movements,
        "screen": screen_data,
        "geometry": t.pop("controls"),
        "calls": t.pop("calls") + calls,
    }


def encode(tok, job):
    seq = g.base.encode(tok, job, p.pairs(), groups=4)
    return [q for i, q in enumerate(seq) if i % 8 in (0, 1, 6, 7)]


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"mint-{job}.json"
    check(
        dest.name == "pivot-553"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-mint-inputs.json"),
        "locked split",
    )
    counters = [[0, 0, 0] for _ in range(38)]
    params = restore = meta = None
    vectors = g.prior.g.iris.r.data()
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    count = 0
    info = {}

    def step(layer, lm, head, i, t):
        nonlocal params, restore, meta, count
        if i == 0:
            t["serial"] = count
            count += 1
        n = t["serial"]
        pair = p.PANELS[n // 4][:2]
        if i < 36 or i == 37:
            g.base.fold.step(g.base.g, layer, lm, head, i, t, counters)
            return
        v = torch.tensor(vectors[pair], device=head.weight.device, dtype=torch.float64)
        if i == 36:
            if n == 0:
                orig = g.port.pack_model.tensor(
                    source, index, f"{preflight.PREFIX}36.linear_attn.out_proj.weight"
                )
                w = layer.linear_attn.out_proj.weight
                check(
                    w.shape == (2048, 4096)
                    and w.cpu().equal(orig)
                    and orig.dtype == w.dtype,
                    "36 source block",
                )
                info["source36"] = digest(orig)
            with screen(layer, t, i, v):
                g.base.fold.step(g.base.g, layer, lm, head, i, t, counters)
        elif i == 38:
            if n == 0:
                g.base.verify(layer)
                params, restore, meta = configure(
                    layer.linear_attn.out_proj, folder, job
                )
            early(layer, t, n, params, restore, v, pair)
        else:
            late(layer, lm, head, t, n, v)
            print("verified", n + 1, flush=True)

    out = g.port.compute(
        packed, source, job, step, prompts=lambda tok: encode(tok, job)
    )
    check(len(out["rows"]) == count == 16, "all frames")
    out.update(spec=p.spec(), prior=p.PRIOR, fold=counters, blocks=meta, **info)
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
