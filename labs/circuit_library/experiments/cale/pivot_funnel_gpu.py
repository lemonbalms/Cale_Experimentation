"""Transfer, reset or recombine specific states and run all remaining layers."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_crossroads_gpu as old
from experiments.cale import pivot_funnel as p
from experiments.cale.causal_stats import check

st, pre, port, grid = old.st, old.pre, old.port, old.grid
capture, bridge = old.capture, old.bridge


def add(h, d, n):
    check(
        h.dtype == d.dtype == n.dtype and h.shape == d.shape == n.shape, "sum operands"
    )
    return (h.double() + d.double() - n.double()).to(n.dtype)


def inject(v, new):
    y = v.clone()
    size = new.shape[1]
    check(
        0 < size <= 6 and v.shape[1] == 64 and v[:, -size:].shape == new.shape, "suffix"
    )
    y[:, -size:] = new
    check(
        y[:, -size:].equal(new) and y[:, :-size].equal(v[:, :-size]), "suffix exchange"
    )
    return y


def hooked(layer, b, x, *, watch=None, edit=None):
    att = (
        layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    )
    check((watch is None) != (edit is None), "capture or edit")
    seen = set()

    def swap(k, v):
        check(k not in seen and v.shape[:2] == (64, 64), "hook")
        seen.add(k)
        if watch is not None:
            watch[k] = v[:, -6:].clone()
        elif k == edit[0]:
            return inject(v, edit[1])
        return v

    def observe(k):
        def hook(_, args, out):
            if isinstance(out, tuple):
                return (swap(k, out[0]), *out[1:])
            return swap(k, out)

        return hook

    def mid(_, args):
        return (swap("Mid", args[0]), *args[1:])

    with (
        att.register_forward_hook(observe("Att")),
        layer.mlp_hyper_connection.register_forward_pre_hook(mid),
        layer.mlp.register_forward_hook(observe("Mlp")),
    ):
        y = st.forward(layer, b, x)
    check(
        seen == {"Att", "Mlp", "Mid"} and (edit is None or edit[0] in seen), "live edit"
    )
    return y


def heads(layer, b, x, z, clean, edited, replay):
    h, l = clean["heads"], edited["heads"]
    check(
        h.reshape(-1, 64, 4096)[:, :58].equal(l.reshape(-1, 64, 4096)[:, :58]),
        "pre-source",
    )
    for k in ("all",) if replay else p.MASKS:
        mask = p.MASKS[k]
        v = old.patch_heads(h, l, mask)
        check(old.patch_heads(v, h, mask).equal(h), "restore")
        if k == "all":
            check(v.equal(l), "complete head copy")
        yield (
            k,
            bridge.forward(layer, b, x, 35, edit=("heads.all", clean, {"heads": v})),
        )
        if k in ("p123", "all"):
            u = old.patch_heads(l, h, mask)
            check(old.patch_heads(u, v, mask).equal(l), "restore edited")
            name = "pOff" if k == "p123" else "allOff"
            yield (
                name,
                bridge.forward(
                    layer, b, z, 35, edit=("heads.all", edited, {"heads": u})
                ),
            )


def trace(layer, b, x, i, clean, obs, inputs):
    # Change only the recipient's final-token write. The hyperconnection
    # gains and all computations after this site remain live.
    for key in p.WRITES:
        n, h, d, l = (
            obs[k][key][:, -1:] for k in ("native", "all", "allOff", "source")
        )
        for name, base, replacement in (
            ("Only", x, l),
            ("Stop", inputs["source"], n),
            ("Sum", inputs["source"], add(h, d, n)),
        ):
            y = hooked(layer, b, base, edit=(key, replacement))
            ref = clean if name == "Only" else inputs["joint"]
            check(y[:, :63].equal(ref[:, :63]), "final write only")
            yield f"{i}{key}{name}", y
    mid = add(obs["all"]["Mid"], obs["allOff"]["Mid"], obs["native"]["Mid"])
    yield f"{i}Mid", hooked(layer, b, inputs["source"], edit=("Mid", mid))
    if "p123" in inputs:
        for name, base, value in (
            ("pairOnly", x, obs["p123"]),
            ("pairStop", inputs["p123"], obs["native"]),
        ):
            v = hooked(layer, b, base, edit=("Att", value["Att"][:, -1:]))
            ref = clean if name == "pairOnly" else inputs["paired"]
            check(v[:, :63].equal(ref[:, :63]), "isolated pair")
            yield name, v
        v, w = old.old.split(clean, inputs["paired"])
        yield "pairRead", v
        yield "pairBlock", w


def shorten(k):
    # A causal edit after position 58 can never change earlier tokens.
    if k.endswith("Only") or k == "pairRead":
        return 63
    if k in p.MASKS:
        return min(p.MASKS[k][0])
    return 58


def score_pair(lm, head, pair, job, replay):
    def mix(last):
        return lm.hyper_connection_mixer(last[:, None])[:, 0]

    def raw(m):
        return head(m[:, None]).squeeze(1)

    def row(t):
        ix = t["n"]
        return p.ROWS[p.REPEAT[ix - len(p.ROWS)] if replay else ix]

    check(head.bias is None, "linear readout")
    answers = []
    for t in pair:
        ctx, n = row(t)
        part = (p.prev.Panel if replay else p.Panel)(ctx)
        mixed = mix(t["states"]["clean"][:, -1].contiguous().cuda())
        base = raw(mixed)
        ids = capture.labels({"b": t["b"], "n": n}, job, part)
        masked = base.clone()
        masked.scatter_(1, ids[:, :1], float("-inf"))
        values, indices = masked.topk(2)
        answers.append(
            (mixed, base, ids, indices[:, :1], (values[:, 0] == values[:, 1]).tolist())
        )
    rivals = torch.cat([v[3] for v in answers], 1)
    check(answers[0][2].equal(answers[1][2]), "candidates")
    for t, (native, z, ids, _, tie) in zip(pair, answers, strict=True):
        selected = head.weight[torch.cat((ids, rivals), 1)].double()

        def pack(m, v, selected=selected, ids=ids):
            dot = (m.double()[:, None] * selected).sum(-1)
            return torch.cat(
                [capture.scores(v, ids).double(), v.gather(1, rivals).double(), dot], 1
            )

        paths = t.pop("paths")
        items = [pack(native, z)]
        saved = {}
        for key in (p.OLD if replay else p.ARMS)[1:]:
            s, k = key.split(".")
            if k == "sumMix":
                m = add(saved[s + ".all"], saved[s + ".allOff"], native)
            else:
                m = mix(paths.pop(key).cuda())
                if k in ("all", "allOff"):
                    saved[key] = m
            items.append(pack(m, raw(m)))
        check(not paths, "all reported")
        t["out"] = {
            "ids": ids.tolist(),
            "rivals": rivals.tolist(),
            "rivalTies": tie,
            "scores": torch.stack(items).tolist(),
            "nativeHash": pre.digest(z),
        }


def evolve(layer, lm, head, i, pair, job):
    replay = pair[0]["n"] >= len(p.ROWS)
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
        elif i in p.LEVELS:
            native = hooked(layer, b, x, watch=original)
        else:
            native = st.forward(layer, b, x)
        roll = st.forward(layer, rb, t["roll"])
        check(native.roll(17, 0).equal(roll), "permutation")
        t["states"]["clean"] = native.cpu()
        t["roll"] = roll.cpu()
        paths = t.setdefault("paths", {})
        out = {}
        for s in ("late",) if replay else p.SITES:
            obs = {"native": original}
            held = {}
            states = {}

            def put(k, y, out=out, native=native, s=s, states=states):
                name = s + "." + k
                start = shorten(k)
                check(
                    name not in out and y[:, :start].equal(native[:, :start]),
                    "causal prefix",
                )
                if k in p.FOLLOW:
                    states[k] = y[:, 58:].contiguous()
                out[name] = (y[:, 63:] if i == 39 else y[:, start:]).contiguous().cpu()
                if i == 39:
                    out[name] = out[name][:, 0]

            if i == 34:
                sites = p.SITES[s]
                v = capture.old.replace(x, other, sites)
                check(capture.old.replace(v, x, sites).equal(x), "input restore")
                put("source", st.forward(layer, b, v))
            for k in p.arms_at(i - 1, replay):
                tail = paths.pop(s + "." + k)
                z = torch.cat([x[:, : 64 - tail.shape[1]], tail.cuda()], 1)
                if i == 35:
                    edited = {}
                    y = bridge.forward(layer, b, z, i, watch=edited)
                    for name, v in heads(layer, b, x, z, original, edited, replay):
                        put(name, v)
                elif i in p.LEVELS and (k in p.FOLLOW or (i == 38 and k == "p123")):
                    obs[k] = {}
                    y = hooked(layer, b, z, watch=obs[k])
                    if k == "source":
                        held.update(source=z, joint=y)
                    if k == "p123":
                        held.update(p123=z, paired=y)
                else:
                    y = st.forward(layer, b, z)
                put(k, y)
            if i >= 35:
                patch = add(states["all"], states["allOff"], native[:, 58:])
                put(f"sum{i}", inject(native, patch))
            if i in p.LEVELS:
                for name, v in trace(layer, b, x, i, native, obs, held):
                    put(name, v)
        check(not paths and st.forward(layer, b, x).equal(native), "undo")
        t["paths"] = out
    if i == 39:
        score_pair(lm, head, pair, job, replay)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    check(
        dest.name == "pivot-720"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-funnel-inputs.json"),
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
        gap = 2 if row < len(p.ROWS) else 1
        if row % (2 * gap) < gap:
            buf[row] = t
        else:
            peer = buf.pop(row - gap)
            diff = peer["b"][0]["x"] != t["b"][0]["x"]
            check(diff[:, 18].all() and int(diff.sum()) == 64, "one word")
            evolve(layer, lm, head, i, [peer, t], job)
        if row == p.CELLS - 1:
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
