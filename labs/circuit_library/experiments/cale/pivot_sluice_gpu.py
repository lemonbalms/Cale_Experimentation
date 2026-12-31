"""Intervene before Q/K normalization, isolate one output, then rerun the model."""

import json
from contextlib import ExitStack

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_funnel_gpu as old
from experiments.cale import pivot_sluice as p
from experiments.cale.causal_stats import check

st, pre, port, grid = old.st, old.pre, old.port, old.grid
capture, bridge = old.capture, old.bridge


def tip(heads):
    return heads.reshape(-1, 64, 16, 256)[:, 60, 7]


def put_tip(heads, value):
    out = heads.clone(memory_format=torch.contiguous_format)
    tip(out).copy_(value)
    return out


def read(layer, b, x):
    """Keep only the raw inputs of interest and all pre-o_proj head outputs."""
    tape = {}

    def capture_projection(k):
        def observe(_, args, y):
            width = 8192 if k == "q" else 512
            check(y.shape == (64, 64, width) and k not in tape, "projection")
            tape[k] = (y[:, 60, 3584:4096] if k == "q" else y[:, 58:61]).clone()

        return observe

    a = layer.self_attn
    with ExitStack() as s:
        for k in "qkv":
            s.enter_context(
                getattr(a, k + "_proj").register_forward_hook(capture_projection(k))
            )
        out = bridge.forward(layer, b, x, 35, watch=tape)
    check(all(k in tape for k in ["q", "k", "v", "heads"]), "capture")
    tape.pop("attention")
    return out, tape


def hybrid(k, y, base, source, mask):
    z = y.clone()
    if k == "q":
        current = z[:, 60, 3584:4096]
        check(current.equal(base[k]), "raw query repeat")
        for i in range(2):
            if mask & (1 << i):
                part = slice(i * 256, (i + 1) * 256)
                current[:, part].copy_(source[k][:, part])
    else:
        current = z[:, 58:61]
        check(current.equal(base[k]), "raw KV repeat")
        if mask & (4 if k == "k" else 8):
            current[:, 0].copy_(source[k][:, 0])
        if mask & 16:
            current[:, 1:].copy_(source[k][:, 1:])
    return z


def cube(layer, b, x, base, source, mask):
    # K and V are shared. Return only the selected head at the selected query
    # to the native model so the other 15 heads cannot carry the injected edit.
    hits = set()
    result = []

    def projection(k):
        def edit(_, args, y):
            check(k not in hits, "single raw write")
            hits.add(k)
            return hybrid(k, y, base, source, mask)

        return edit

    def isolate(_, args):
        check(hits == set("qkv") and not result, "factor hooks")
        h = tip(args[0]).clone()
        result.append(h)
        return (put_tip(base["heads"], h), *args[1:])

    att = layer.self_attn
    with ExitStack() as hooks:
        for k in "qkv":
            hooks.enter_context(
                getattr(att, k + "_proj").register_forward_hook(projection(k))
            )
        hooks.enter_context(att.o_proj.register_forward_pre_hook(isolate))
        y = st.forward(layer, b, x)
    (h,) = result
    return y, h


def geometry(d, other):
    """Cross-fit with the other block's other question, panel and background."""
    # The calibration pass stores donor rows on CPU. Move only their mean.
    mean = other.double().mean(0).to(d.device)
    check(mean.norm() > 0, "nonzero direction")
    axis = mean / mean.norm()
    along = (d * axis).sum(-1, keepdim=True) * axis
    return {
        "axis": along,
        "rest": d - along,
        "mean": mean.expand_as(d),
        "roll": along.roll(31, -1),
        "reverse": -along,
    }


def weight_runs(layer, b, x, z, ref):
    # Restore from the independent CPU copy of the original checkpoint.
    w = layer.self_attn.q_proj.weight
    for k in p.WEIGHTS:
        start = int(k[1:]) * 512 + 256 * (k[0] == "G")
        rows = w[start : start + 256]
        saved = ref[start : start + 256].to(w.device)
        check(saved.equal(rows) and bool(saved.any()), "weight rows")
        try:
            rows.zero_()
            a = st.forward(layer, b, x)
            d = st.forward(layer, b, z)
        finally:
            rows.copy_(saved)
        check(rows.equal(saved), "query parameter restoration")
        yield k + "N", a
        yield k + "J", d


def branches(layer, b, x, z, n, l, base, source, other, context, ref):
    a, d = base["heads"], source["heads"]
    delta = tip(d).double() - tip(a).double()
    check(delta.cpu().equal(context["delta"]), "prepass")
    changes = geometry(delta, other)
    context["audit"] = {"delta": delta.tolist(), "errors": []}

    def edited(v, joint=False):
        return bridge.forward(
            layer,
            b,
            z if joint else x,
            35,
            edit=("heads.all", source if joint else base, {"heads": v}),
        )

    ht = {}
    for i, k in enumerate(p.CUBE):
        y, h = cube(layer, b, x, base, source, i)
        check(y[:, :60].equal(n[:, :60]), "pre-target")
        if i == 0:
            check(y.equal(n) and h.equal(tip(a)), "zero mask")
        if i == 31:
            check(h.equal(tip(d)), "all raw factors reproduce natural read")
            end = y
        ht[i] = h
        context["audit"]["errors"].append(
            (h.double() - tip(d).double()).square().sum(-1).tolist()
        )
        yield k, y
    for i in p.CUTS:
        yield f"stop{i}", edited(put_tip(d, ht[31 ^ i]), True)
    for key in p.CROSS:
        yield key, edited(put_tip(a, tip(a).double() + changes[key]))
    for key, mask in p.MASKS.items():
        sent = old.old.patch_heads(a, d, mask)
        reset = old.old.patch_heads(d, a, mask)
        check(
            old.old.patch_heads(sent, a, mask).equal(a)
            and old.old.patch_heads(reset, sent, mask).equal(d),
            "patch roundtrip",
        )
        h = edited(sent)
        off = edited(reset, True)
        if key == "tip":
            check(end.equal(h), "factor and whole-head transfer")
            restored = old.old.patch_heads(reset, sent, mask)
        yield key, h
        yield key + "Off", off
        yield key + "Sum", old.inject(n, old.add(h[:, 58:], off[:, 58:], n[:, 58:]))
    yield from weight_runs(layer, b, x, z, ref)
    check(edited(restored, True).equal(l), "joint after reinsertion")


def inputs(t):
    x = t["states"]["clean"].cuda()
    z = torch.cat((x[:, :58], t["paths"]["joint"].cuda()), 1)
    return x, z


def calibrate(layer, rows):
    for t in rows:
        x, z = inputs(t)
        b = t["b"][0]
        a = read(layer, b, x)[1]
        d = read(layer, b, z)[1]
        t["delta"] = (tip(d["heads"]).double() - tip(a["heads"]).double()).cpu()


def evolve(layer, lm, head, i, pair, job, ref=None, rows=None):
    sources = [t["states"]["clean"].cuda() for t in pair]
    a, h = sources
    check(a[:, :18].equal(h[:, :18]) and (a[:, 18] != h[:, 18]).any(-1).all(), "word")
    if i == 0:
        check(a[:, 19:].equal(h[:, 19:]), "embedding")
    for j, t in enumerate(pair):
        x, other = sources[j], sources[1 - j]
        b, rb = t["b"]
        if i == 35:
            native, base = read(layer, b, x)
        else:
            native = st.forward(layer, b, x)
        roll = st.forward(layer, rb, t["roll"])
        check(native.roll(17, 0).equal(roll), "permutation")
        t["states"]["clean"] = native.cpu()
        t["roll"] = roll.cpu()
        paths = t.setdefault("paths", {})
        out = {}

        def put(k, y, out=out, native=native):
            check(k not in out, "duplicate")
            if k[0] in "QG":
                check(
                    y[:, :40].equal(y[:1, :40].expand(len(y), -1, -1)), "weight prefix"
                )
                value = (y[:1, :40].contiguous().cpu(), y[:, 40:].contiguous().cpu())
            else:
                check(y[:, :58].equal(native[:, :58]), "prefix")
                value = y[:, 58:].contiguous().cpu()
            out[k] = value if i != 39 else y[:, -1].contiguous().cpu()

        if i == 34:
            for k, sites in p.ORIGINS.items():
                mixed = capture.old.replace(x, other, sites)
                check(capture.old.replace(mixed, x, sites).equal(x), "34 undo")
                put(k, st.forward(layer, b, mixed))
        if i == 35:
            tapes = {}
            for k in p.ORIGINS:
                z = torch.cat((x[:, :58], paths.pop(k).cuda()), 1)
                y, tape = read(layer, b, z)
                tapes[k] = tip(tape["heads"]).clone()
                if k == "joint":
                    joint, source, l = z, tape, y
                put(k, y)
            check(
                tapes["first"].equal(tapes["joint"])
                and tapes["second"].equal(tip(base["heads"])),
                "causal read at 60",
            )
            for k, y in branches(
                layer,
                b,
                x,
                joint,
                native,
                l,
                base,
                source,
                rows[p.donor(t["n"])]["delta"],
                t,
                ref,
            ):
                put(k, y)
        elif i > 35:
            for k in tuple(paths):
                tail = paths.pop(k)
                if isinstance(tail, tuple):
                    z = torch.cat(
                        (tail[0].cuda().expand(len(x), -1, -1), tail[1].cuda()), 1
                    )
                else:
                    z = torch.cat((x[:, :58], tail.cuda()), 1)
                put(k, st.forward(layer, b, z))
        check(not paths and st.forward(layer, b, x).equal(native), "undo")
        t["paths"] = out
    if i == 39:
        score_pair(lm, head, pair, job)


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
            "signal": t.pop("audit"),
        }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    check(
        dest.name == "pivot-726"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-sluice-inputs.json"),
        "new inputs",
    )
    reference = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    buf, counts = {}, []
    rows = []
    ref = None
    n = 0

    def step(layer, lm, head, i, t):
        nonlocal n, ref
        row = n % len(p.ROWS)
        check(n // len(p.ROWS) == i and (layer.ple is not None) == (i == 1), "layer")
        n += 1
        if not row:
            layer.mlp.experts = grid.Fold(layer.mlp.experts.ex)
            check(not buf and not rows, "buffer")
            if i == 0:
                check(
                    pre.projection(lm.layers[35], source, index)
                    == reference["projection"],
                    "weight",
                )
        t["n"] = row
        if i == 35:
            if not row:
                ref = (
                    port.pack_model.tensor(
                        source, index, preflight.PREFIX + "35.self_attn.q_proj.weight"
                    )
                    .cpu()
                    .clone()
                )
                check(pre.digest(ref) == reference["factors"]["q_proj"], "saved rows")
            rows.append(t)
            if len(rows) < len(p.ROWS):
                return
            calibrate(layer, rows)
            for u in range(len(rows)):
                if u % 4 < 2:
                    evolve(layer, lm, head, i, [rows[u], rows[u + 2]], job, ref, rows)
            rows.clear()
            ref = None
        elif row % 4 < 2:
            buf[row] = t
        else:
            peer = buf.pop(row - 2)
            diff = peer["b"][0]["x"] != t["b"][0]["x"]
            check(diff[:, 18].all() and int(diff.sum()) == 64, "one word")
            evolve(layer, lm, head, i, [peer, t], job)
        if row == len(p.ROWS) - 1:
            if i >= 34:
                print("completed", i, flush=True)
            ex = layer.mlp.experts
            total = p.CALLS[i]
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
        n == 40 * len(p.ROWS)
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
