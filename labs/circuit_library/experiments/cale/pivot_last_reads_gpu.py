"""Route prefix states into a live last query. Recompute the full model after edits."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_last_reads as p
from experiments.cale import pivot_sluice_gpu as g
from experiments.cale.causal_stats import check

st, pre, port, grid, capture = g.st, g.pre, g.port, g.grid, g.capture


def route_input(a, d, last, x, y, bit):
    """Positions before 61 must agree. Position 63 always uses its own trajectory."""
    z = a.clone()
    if x & bit:
        z[:, 61] = d[:, 61]
    if y & bit:
        z[:, 62] = d[:, 62]
    z[:, 63] = last
    return z


def routes(layer, b, i, origin, observed, history):
    bit = 1 << (i - 34)
    prev = bit - 1
    end = 2 * bit - 1
    out = {}
    labels = {v: k for k, v in p.ROUTES.items()}
    for bg, (low, high) in p.PAIRS.items():
        a, d = origin[low], origin[high]
        check(a[:, :61].equal(d[:, :61]), "earlier prefix")
        for x, y in p.histories(i):
            last = (
                a[:, 63]
                if i == 34
                else history[p.label(bg, x & prev, y & prev)].to(a.device)
            )
            z = route_input(a, d, last, x, y, bit)
            v = st.forward(layer, b, z)
            if x == y and x in (0, end):
                key = low if x == 0 else high
                check(
                    z.equal(origin[key]) and v.equal(observed[key]), "endpoint recovery"
                )
            key = f"{bg}.{labels[x, y]}" if i == 39 else p.label(bg, x, y)
            out[key] = v[:, 63].contiguous().cpu()
    if i == 34:
        check(not history, "initial histories")
    else:
        check(
            set(history)
            == {p.label(bg, x, y) for bg in p.PAIRS for x, y in p.histories(i - 1)},
            "previous routes",
        )
    check(len(out) == 2 * len(p.histories(i)), "read coverage")
    return out


def head_copy(layer, b, x, base, other, head):
    mask = ((60,), (head,))
    v = g.old.old.patch_heads(base["heads"], other["heads"], mask)
    check(
        g.old.old.patch_heads(v, base["heads"], mask).equal(base["heads"]), "head undo"
    )
    return g.bridge.forward(layer, b, x, 35, edit=("heads.all", base, {"heads": v}))


def crossing(layer, b, origin, observed, tapes):
    ts = {k: g.tip(t["heads"]) for k, t in tapes.items()}
    check(
        ts["native"].equal(ts["second"]) and ts["joint"].equal(ts["first"]),
        "earlier read",
    )
    cache = {}
    for k, (a, d, mask) in p.CROSS.items():
        if not mask:
            v = head_copy(layer, b, origin[a], tapes[a], tapes[d], 7)
        else:
            v, h = g.cube(layer, b, origin[a], tapes[a], tapes[d], mask)
            if mask == 31:
                check(h.equal(ts[d]), "whole read")
        check(v[:, :60].equal(observed[a][:, :60]), "only single read")
        cache[k] = v[:, 58:].clone()
        yield k, v
    n = observed["native"]
    for k, (a, t) in p.SUMS.items():
        u = observed[a][:, 58:] if a in observed else cache[a]
        yield k, g.old.inject(n, g.old.add(u, cache[t], n[:, 58:]))


def parameters(layer, b, origin, observed, tapes, ref):
    for bank in (0, 1):
        select = slice(bank * 256, (bank + 1) * 256)
        rows = [getattr(layer.self_attn, k).weight[select] for k in ref]
        saved = [ref[k][select].to(rows[0].device) for k in ref]
        check(
            len(rows) == 2
            and all(
                x.equal(y) and bool(x.any()) for x, y in zip(rows, saved, strict=True)
            ),
            "shared rows",
        )
        results = []
        try:
            for x in rows:
                x.zero_()
            for tag, key in (("N", "native"), ("J", "joint")):
                v, ab = g.read(layer, b, origin[key])
                results.append((f"bank{bank}" + tag, v))
                if bank == 0:
                    for h in (7, 6):
                        u = head_copy(layer, b, origin[key], ab, tapes[key], h)
                        check(u[:, :60].equal(v[:, :60]), "rescue scope")
                        results.append((f"rescue{h}" + tag, u))
        finally:
            for x, checkpoint in zip(rows, saved, strict=True):
                x.copy_(checkpoint)
        for key in ("native", "joint"):
            check(
                st.forward(layer, b, origin[key]).equal(observed[key]),
                "checkpoint replay",
            )
        yield from results


def advance(layer, t, x, other, b, i, native, base, ref):
    paths = t.pop("paths", {})
    out = {}
    origin = {"native": x}
    observed = {"native": native}
    tapes = {"native": base}

    def store(k, y):
        check(k not in out, "arm")
        if i == 39:
            out[k] = y[:, -1].contiguous().cpu()
        elif k in p.PARAM:
            check(
                y[:, :40].equal(y[:1, :40].expand(len(y), -1, -1)),
                "shared parameter prefix",
            )
            out[k] = (y[:1, :40].contiguous().cpu(), y[:, 40:].contiguous().cpu())
        else:
            check(y[:, :58].equal(native[:, :58]), "clean prefix")
            out[k] = y[:, 58:].contiguous().cpu()

    for k, positions in p.ORIGINS.items():
        if i == 34:
            z = capture.old.replace(x, other, positions)
            check(capture.old.replace(z, x, positions).equal(x), "34 undo")
        else:
            z = g.old.inject(x, paths.pop(k).to(x.device))
        origin[k] = z
        if i == 35 and k != "markers":
            v, tapes[k] = g.read(layer, b, z)
        else:
            v = st.forward(layer, b, z)
        observed[k] = v
        store(k, v)

    reads = routes(layer, b, i, origin, observed, t.pop("reads", {}))
    if i == 39:
        out.update(reads)
    else:
        t["reads"] = reads
    if i == 35:
        for k, v in crossing(layer, b, origin, observed, tapes):
            store(k, v)
        for k, v in parameters(layer, b, origin, observed, tapes, ref):
            store(k, v)
    if i > 35:
        for k in (*p.CROSS, *p.SUMS, *p.PARAM):
            value = paths.pop(k)
            if k in p.PARAM:
                head, tail = value
                z = torch.cat(
                    (head.to(x.device).expand(len(x), -1, -1), tail.to(x.device)), 1
                )
            else:
                z = g.old.inject(x, value.to(x.device))
            store(k, st.forward(layer, b, z))
    check(not paths, "all consumed")
    t["paths"] = out


def evolve(layer, lm, head, i, pair, job, ref=None):
    sources = [t["states"]["clean"].cuda() for t in pair]
    a, h = sources
    check(a[:, :18].equal(h[:, :18]) and (a[:, 18] != h[:, 18]).any(-1).all(), "word")
    if i == 0:
        check(a[:, 19:].equal(h[:, 19:]), "embedding")
    for j, t in enumerate(pair):
        x, other = sources[j], sources[1 - j]
        b, rb = t["b"]
        if i == 35:
            native, base = g.read(layer, b, x)
        else:
            native, base = st.forward(layer, b, x), None
        roll = st.forward(layer, rb, t["roll"])
        check(native.roll(17, 0).equal(roll), "permutation")
        t["states"]["clean"] = native.cpu()
        t["roll"] = roll.cpu()
        if i >= 34:
            advance(layer, t, x, other, b, i, native, base, ref)
        check(st.forward(layer, b, x).equal(native), "undo")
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
        }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    check(
        dest.name == "pivot-732"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-last-reads-inputs.json"),
        "new inputs",
    )
    reference = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    buf, counts = {}, []
    ref = None
    n = 0

    def step(layer, lm, head, i, t):
        nonlocal n, ref
        row = n % len(p.ROWS)
        check(n // len(p.ROWS) == i and (layer.ple is not None) == (i == 1), "layer")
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
        if i == 35 and not row:
            ref = {}
            for k in ("k_proj", "v_proj"):
                x = (
                    port.pack_model.tensor(
                        source, index, preflight.PREFIX + f"35.self_attn.{k}.weight"
                    )
                    .cpu()
                    .clone()
                )
                check(pre.digest(x) == reference["factors"][k], "saved rows")
                ref[k] = x
        if row % 4 < 2:
            buf[row] = t
        else:
            peer = buf.pop(row - 2)
            diff = peer["b"][0]["x"] != t["b"][0]["x"]
            check(diff[:, 18].all() and int(diff.sum()) == 64, "one word")
            evolve(layer, lm, head, i, [peer, t], job, ref)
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
