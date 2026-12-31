"""Paired interventions at layer 35, intact residual controls, and raw writes at 38."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_crossroads as p
from experiments.cale import pivot_transit_gpu as old
from experiments.cale.causal_stats import check

st, pre, port, grid = old.st, old.pre, old.port, old.grid
capture, bridge = old.capture, old.bridge


def patch_heads(x, other, mask):
    positions, heads = mask
    y = x.clone(memory_format=torch.contiguous_format)
    check(x.shape == other.shape and x.shape[-1] == 4096, "shape")
    shape = (-1, 64, 16, 256)
    # Index the Cartesian product. A pair of index vectors would select the diagonal.
    j = torch.tensor(positions, device=x.device)[:, None]
    h = torch.tensor(heads, device=x.device)[None, :]
    y.view(*shape)[:, j, h, :] = other.reshape(*shape)[:, j, h, :]
    return y


def project(layer, b, x, z, clean, edited):
    a, d = clean["heads"], edited["heads"]
    check(
        a.reshape(-1, 64, 4096)[:, :58].equal(d.reshape(-1, 64, 4096)[:, :58]),
        "early prefix",
    )
    for name, mask in p.MASKS.items():
        v = patch_heads(a, d, mask)
        check(patch_heads(v, a, mask).equal(a), "undo mask")
        if name == "all":
            check(v.equal(d), "all heads")
        if name.startswith("omit"):
            h = int(name[4:])
            restored = patch_heads(v, d, (p.PREFINAL, (h,)))
            check(
                restored.equal(
                    patch_heads(a, d, p.MASKS["early" if h < 8 else "other"])
                ),
                "head restore",
            )
        yield (
            name,
            bridge.forward(layer, b, x, 35, edit=("heads.all", clean, {"heads": v})),
        )
        if name in p.BOTH:
            u = patch_heads(d, a, mask)
            check(patch_heads(u, v, mask).equal(d), "complement")
            yield (
                name + "Off",
                bridge.forward(
                    layer, b, z, 35, edit=("heads.all", edited, {"heads": u})
                ),
            )


def knockout(layer, b, x, h, native):
    w = layer.self_attn.o_proj.weight
    check(w.ndim == 2 and w.shape[1] == 4096 and 0 <= h < 16, "output weight")
    block = w[:, 256 * h : 256 * (h + 1)]
    orig = block.clone()
    check(bool(orig.any()), "active block")
    try:
        block.zero_()
        result = st.forward(layer, b, x)
    finally:
        block.copy_(orig)
    check(st.forward(layer, b, x).equal(native), "parameter replay")
    return result


def writes(layer, b, x, *, watch=None, clamp=None):
    check((watch is None) != (clamp is None), "one operation")
    seen = set()

    def hook(key):
        def observe(_, args, out):
            v = out[0] if isinstance(out, tuple) else out
            check(v.ndim == 3 and v.shape[:2] == (64, 64) and key not in seen, "write")
            seen.add(key)
            if watch is not None:
                watch[key] = v[:, -1].clone()
            elif key == clamp[0]:
                y = v.clone()
                y[:, -1] = clamp[1][key]
                check(y[:, -1].equal(clamp[1][key]), "raw clamp")
                return (y, *out[1:]) if isinstance(out, tuple) else y

        return observe

    att = (
        layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    )
    with (
        att.register_forward_hook(hook("Att")),
        layer.mlp.register_forward_hook(hook("Mlp")),
    ):
        y = st.forward(layer, b, x)
    check(
        seen == {"Att", "Mlp"} and (watch is not None or clamp[0] in seen), "coverage"
    )
    return y


def score_pair(lm, head, pair, job):
    raw = capture.old.raw
    base = [
        raw(lm, head, t["states"]["clean"][:, -1].contiguous().cuda()) for t in pair
    ]
    ans = []
    ties = []
    for t, z in zip(pair, base, strict=True):
        ctx, n = p.ROWS[t["n"]]
        ids = capture.labels({"b": t["b"], "n": n}, job, p.Panel(ctx))
        masked = z.clone()
        masked.scatter_(1, ids[:, :1], float("-inf"))
        values, indices = masked.topk(2)
        ties.append((values[:, 0] == values[:, 1]).tolist())
        ans.append((ids, indices[:, :1]))
    check(ans[0][0].equal(ans[1][0]), "fixed candidates")
    rivals = torch.cat([v for _, v in ans], 1)
    for t, z, (ids, _), tie in zip(pair, base, ans, ties, strict=True):

        def scores(v, ids=ids):
            return torch.cat([capture.scores(v, ids), v.gather(1, rivals).float()], 1)

        out = t.pop("paths")
        check(set(out) == set(p.ARMS[1:]), "arms")
        rows = [scores(z)]
        for k in p.ARMS[1:]:
            rows.append(scores(raw(lm, head, out.pop(k).cuda())))
        t["out"] = {
            "ids": ids.tolist(),
            "rivals": rivals.tolist(),
            "rivalTies": tie,
            "scores": torch.stack(rows).tolist(),
            "nativeHash": pre.digest(z),
        }


def evolve(layer, lm, head, i, pair, job):
    inputs = [t["states"]["clean"].cuda() for t in pair]
    a, h = inputs
    check(a[:, :18].equal(h[:, :18]) and (a[:, 18] != h[:, 18]).any(-1).all(), "word")
    if i == 0:
        check(a[:, 19:].equal(h[:, 19:]), "embedding")
    for j, t in enumerate(pair):
        x, other = inputs[j], inputs[1 - j]
        b, rb = t["b"]
        original = {}
        if i == 35:
            native = bridge.forward(layer, b, x, i, watch=original)
        elif i == 38:
            native = writes(layer, b, x, watch=original)
        else:
            native = st.forward(layer, b, x)
        roll = st.forward(layer, rb, t["roll"])
        check(native.roll(17, 0).equal(roll), "permutation")
        t["states"]["clean"] = native.cpu()
        t["roll"] = roll.cpu()
        paths = t.setdefault("paths", {})
        out = {}

        def put(k, y, out=out, native=native):
            check(k not in out, "duplicate arm")
            if i == 39:
                out[k] = y[:, -1].contiguous().cpu()
            elif k.startswith("weight"):
                check(
                    y[:, :40].equal(y[:1, :40].expand_as(y[:, :40])), "parameter prefix"
                )
                out[k] = (y[:1, :40].contiguous().cpu(), y[:, 40:].contiguous().cpu())
            else:
                check(y[:, :58].equal(native[:, :58]), "causal prefix")
                out[k] = y[:, 58:].contiguous().cpu()

        if i == 34:
            for s, sites in p.SITES.items():
                v = capture.old.replace(x, other, sites)
                check(capture.old.replace(v, x, sites).equal(x), "input restore")
                put(s + ".source", st.forward(layer, b, v))
        if i == 35:
            for index in p.PARAM:
                put(f"weight{index}", knockout(layer, b, x, index, native))
        for k in tuple(paths):
            tail = paths.pop(k)
            if k.startswith("weight"):
                prefix, last = tail
                z = torch.cat([prefix.cuda().expand(len(x), -1, -1), last.cuda()], 1)
                put(k, st.forward(layer, b, z))
                continue
            s, name = k.split(".")
            z = torch.cat((x[:, :58], tail.cuda()), 1)
            if i == 35:
                edited = {}
                y = bridge.forward(layer, b, z, i, watch=edited)
                for arm, v in project(layer, b, x, z, original, edited):
                    put(s + "." + arm, v)
            else:
                y = st.forward(layer, b, z)
            put(k, y)
            if i == 37 and name == "early":
                put(k + "37", old.split(native, y)[0])
            if i == 38:
                if name in p.SERIAL:
                    u, v = old.split(native, y)
                    put(k + "38", u)
                    put(k + "Stop", v)
                if name in p.WRITES:
                    for key in ("Att", "Mlp"):
                        v = writes(layer, b, z, clamp=(key, original))
                        check(v[:, :63].equal(y[:, :63]), "last only")
                        put(k + key, v)
        check(st.forward(layer, b, x).equal(native), "undo")
        t["paths"] = out
    if i == 39:
        score_pair(lm, head, pair, job)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    check(
        dest.name == "pivot-713"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-crossroads-inputs.json"),
        "new inputs",
    )
    reference = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    buf, counts = {}, []
    n = 0

    def step(layer, lm, head, i, t):
        nonlocal n
        row = n % p.CELLS
        check(n // p.CELLS == i and (layer.ple is not None) == (i == 1), "layer")
        n += 1
        if not row:
            layer.mlp.experts = grid.Fold(layer.mlp.experts.ex)
            check(not buf, "buffer")
            if i == 0:
                check(
                    pre.projection(lm.layers[35], source, index)
                    == reference["projection"],
                    "weight",
                )
        t["n"] = row
        if row % 4 < 2:
            buf[row] = t
        else:
            peer = buf.pop(row - 2)
            diff = peer["b"][0]["x"] != t["b"][0]["x"]
            check(diff[:, 18].all() and int(diff.sum()) == 64, "one word")
            evolve(layer, lm, head, i, [peer, t], job)
        if row == p.CELLS - 1:
            if i >= 34:
                print("completed", i, flush=True)
            ex = layer.mlp.experts
            total = p.CELLS * p.CALLS.get(i, 3)
            check(
                ex.calls == total and ex.audits == total - 1 and ex.full == 1,
                "expert audit",
            )
            counts.append([ex.calls, ex.full, ex.audits, ex.fallback])
            if i == 35:
                check(
                    pre.digest(layer.self_attn.o_proj.weight) == reference["projection"]
                    and capture.old.capture.check_weights(layer, source, index)
                    == reference["factors"],
                    "unchanged",
                )

    result = port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
    )
    check(
        n == 40 * p.CELLS
        and not buf
        and all(result[k] == reference[k] for k in ("weights", "source", "prior")),
        "checkpoint",
    )
    result.update(
        spec=p.spec(),
        fold=counts,
        undo_layers=40,
        projection=reference["projection"],
        factors=reference["factors"],
    )
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    run(**vars(port.cli.cli().parse_args()))
