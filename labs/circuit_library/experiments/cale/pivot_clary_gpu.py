"""Pin channel 140 and trace the four writes through the actual two-layer suffix."""

import json
import time
from contextlib import ExitStack
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_clary as p
from experiments.cale import pivot_clary_prefix as pre
from experiments.cale import pivot_clary_routes as routes
from experiments.cale import pivot_mace_gpu as old
from experiments.cale.causal_stats import check
from experiments.cale.pivot_lexeme_gpu import ReusePrefix

s, st, f, port = old.s, old.st, old.f, pre.port
last = routes.last


def early_run(layer, t, edit=None):
    r = {}

    def inject(_, args):
        if edit is not None:
            check(args[0][:, -1].equal(t["A"]), "original A")
            return (old.replace_last(args[0], edit),)

    def mlp(_, args, out):
        r["A"] = out[1][:, -1].clone()
        r["gain"] = out[2][:, -1].clone()

    def grab(key):
        def hook(_, args, out):
            r[key] = last(out[0] if isinstance(out, tuple) else out)

        return hook

    def selected(_, args, out):
        r.update(
            x=last(args[0]), ids=last(args[1]), weight=last(args[2]), routed=last(out)
        )

    with (
        s.c.audited(layer, t),
        layer.mlp_hyper_connection.register_forward_pre_hook(inject),
        layer.mlp_hyper_connection.register_forward_hook(mlp),
        layer.mlp.gate.register_forward_hook(grab("logits")),
        layer.mlp.experts.register_forward_hook(selected),
        layer.mlp.shared_expert.register_forward_hook(grab("shared")),
        layer.mlp.shared_expert_gate.register_forward_hook(grab("gate")),
        layer.mlp.register_forward_hook(grab("mlp")),
    ):
        y = st.forward(layer, t["b"][0], t["source"])
    r["extra"] = r["shared"] * r["gate"].sigmoid()
    r["M"] = s.c.product(r["mlp"], r["gain"])
    check(
        (edit is None or r["A"].equal(edit))
        and (r["routed"] + r["extra"]).equal(r["mlp"])
        and (r["A"] + r["M"]).equal(y[:, -1]),
        "MLP38",
    )
    return y.cpu(), r


def early(layer, pair, v):
    old.g.base.verify(layer)
    ref = []
    for t in pair:
        h, r = early_run(layer, t)
        t["A"] = r["A"]
        t["M"] = r["M"].cpu()
        t["native"] = h
        s.c.permute(layer, t, h, 38)
        ref.append(r)
    check(
        pair[0]["b"][0]["x"][:, 40:56:3].equal(pair[1]["b"][0]["x"][:, 40:56:3]),
        "donors",
    )
    for n, (t, r) in enumerate(zip(pair, ref, strict=True)):
        edits, inverse, t["geo"] = old.prev.controls(
            r["A"], ref[1 - n]["A"], v.to(r["A"].device)
        )
        t["data"] = []
        for edit in edits:
            y, b = early_run(layer, t, edit)
            check(y[:, :-1].equal(t["native"][:, :-1]), "38 prefix")
            values, meta = routes.replay(layer, r, b)
            restored = [
                (edit + s.c.product(x + b["extra"], b["gain"])).cpu() for x in values
            ]
            t["data"].append((edit.cpu(), b["M"].cpu(), restored, meta))
        y, b = early_run(layer, t, inverse)
        check(y.equal(t["native"]) and all(r[k].equal(b[k]) for k in r), "38 undo")
        t["undo"] = y[:, -1].clone()
        t["A"] = r["A"].cpu()
        t.pop("source")
    old.g.base.verify(layer)


def terminal_run(layer, t, state, donor=None):
    # Install both attention overrides before the independent capture hooks.
    meta = {}

    def gate(_, args, out):
        meta["logits"] = last(out[0])

    def down(_, args):
        meta["mid"] = last(args[0])

    with ExitStack() as stack:
        if donor is not None:
            old.m.final.w.hooks(stack, layer, donor, 4, False)
        stack.enter_context(layer.mlp.gate.register_forward_hook(gate))
        stack.enter_context(
            layer.mlp.shared_expert.down_proj.register_forward_pre_hook(down)
        )
        y, r = old.m.final.capture(layer, t["b"][0], state)
    r.update(meta)
    if donor is not None:
        check(
            all(r[k].equal(donor[k]) for k in ("attn", "attn_gain", "attention")),
            "forced T",
        )
    return y, r


def held(layer, r, product):
    mid = r["mid"].clone()
    mid[:, 140] = product
    shared = f.old.project(layer.mlp.shared_expert.down_proj, mid)
    if r["mid"][:, 140].equal(product):
        check(shared.equal(r["shared"]), "identical shared projection")
    r["held_extra"] = shared * r["gate"].sigmoid()
    return s.c.product(r["routed"] + r["held_extra"], r["mlp_gain"])


def join(host, changed, bits):
    a, m, t, l = (
        part[int(bit)]
        for part, bit in zip(zip(host, changed, strict=True), bits, strict=True)
    )
    return ((a + m) + t) + l


def pack(y, tokens, cue, rival):
    # Columns are target, rival, B, four middle scores, best outside and its ID,
    # followed by the original first and second IDs and their full-vocabulary scores.
    check(torch.isfinite(y).all(), "finite logits")
    values, ids = y.topk(2)
    answers = y.gather(
        1,
        torch.cat(
            [
                tokens[:, cue : cue + 1],
                rival[:, None],
                torch.full_like(rival[:, None], 33),
                tokens[:, 1:5],
            ],
            1,
        ),
    )
    rest = y.scatter(1, tokens, -torch.inf)
    high, best = rest.max(1, keepdim=True)
    return torch.cat(
        [answers.float(), high.float(), best.float(), ids.float(), values.float()], 1
    ).tolist()


def terminal(layer, lm, head, t, job):
    i = t["n"]
    device = head.weight.device
    tokens = t["b"][0]["x"][:, 40:56:3].long()
    alt = torch.tensor(
        [ord(c) - 33 for pair in p.rival(i)[job::3] for c in pair], device=device
    )
    check(
        tokens.tolist()
        == [[ord(c) - 33 for c in w] for pair in p.words(i)[job::3] for w in pair],
        "list alignment",
    )

    def raw(x):
        return f.raw(lm, head, x)

    def score(x):
        return pack(raw(x), tokens, p.position(i), alt)

    rolled = st.forward(layer, t["b"][1], t.pop("roll"))
    grid = layer.mlp.experts
    saved = None
    with patch.object(layer.mlp, "experts", ReusePrefix(grid)):
        native, ref = terminal_run(layer, t, t["native"])
        check(
            rolled.equal(native.roll(17, 0))
            and raw(rolled[:, -1]).equal(raw(native[:, -1]).roll(17, 0)),
            "39 permutation",
        )
        del rolled
        product = ref["mid"][:, 140]
        a, b = t["A"].to(device), t["M"].to(device)
        host = (a, b, ref["attention"], held(layer, ref, product))
        check(join(host, host, "0000").equal(native[:, -1]), "host endpoint")
        out = {"baseline": score(native[:, -1]), "arms": {}, "geo": t.pop("geo")}
        calls = 0

        def run(h, donor=None):
            nonlocal calls
            state = old.replace_last(t["native"], h.cpu())
            y, r = terminal_run(layer, t, state, donor)
            check(y[:, :-1].equal(native[:, :-1]), "39 prefix")
            write = held(layer, r, product)
            calls += 1
            return r["z"] + write, write, r

        for arm, (x, m, route38, flag38) in zip(p.ARMS, t.pop("data"), strict=True):
            x, m = x.to(device), m.to(device)
            total, l, live = run(x + m)
            changed = (x, m, live["attention"], l)
            check(join(host, changed, "1111").equal(total), "changed endpoint")
            if arm == "axis":
                saved = ((x + m).cpu(), live, total)
            scored = {bits: score(join(host, changed, bits)) for bits in p.VERTICES[1:]}
            for name, h, donor in [
                ("PA", x + b, None),
                ("PM", a + m, None),
                ("PT", a + b, live),
                ("NT", x + m, ref),
            ]:
                scored[name] = score(run(h, donor)[0])
            route39, flag39 = routes.replay(layer, ref, live)
            for key, early_state, late_routed in zip(
                p.ROUTES, route38, route39, strict=True
            ):
                scored["38" + key] = score(run(early_state)[0])
                write = s.c.product(late_routed + live["held_extra"], live["mlp_gain"])
                scored["39" + key] = score(live["z"] + write)
            check(set(scored) == set(p.SCORES), "every condition")
            out["arms"][arm] = {"scores": scored, "r38": flag38, "r39": flag39}
    check(calls == 40, "all propagated runs")
    state, live, expected = saved
    old.clamp(
        layer,
        t,
        old.replace_last(t["native"], state),
        live,
        product,
        expected,
        lm,
        head,
    )
    undo = st.forward(
        layer, t["b"][0], old.replace_last(t.pop("native"), t.pop("undo"))
    )
    check(
        undo.equal(native) and raw(undo[:, -1]).equal(raw(native[:, -1])),
        "exact restoration",
    )
    check(len(t["calls"]) == 8, "38 and direct clamp")
    out.update(calls=t["calls"], propagated=calls)
    t["out"] = out


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"trace-{job}.json"
    prefix = dest / f"prefix-{job}.json"
    start = preflight.read(prefix)
    check(
        dest.name == "pivot-605"
        and not path.exists()
        and start["spec"]
        == p.spec()
        == preflight.read(p.ROOT / "pivot-clary-inputs.json")
        and start["axis"] == p.AXIS == pre.sha(folder / "axes.safetensors")
        and start["job"] == job
        and len(start["rows"]) == 24,
        "inputs",
    )
    lm, head, tok = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(pre.sha(idx) == p.spec()["index"], "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    weights = port.ferry.verify(lm, source, index)
    check(all(start["weights"][k] == v for k, v in weights.items()), "decoder identity")
    saved = port.pack_model.tensor(
        source, index, f"{preflight.PREFIX}38.{start['source']}.weight"
    )
    check(
        lm.layers[38].linear_attn.out_proj.weight.cpu().equal(saved)
        and port.ferry.edit.digest(saved) == start["weights"]["source38"],
        "attention identity",
    )
    seq = p.encode(tok, job)
    check(lab_plan.digest(seq) == start["tokens"], "token alignment")
    v = old.prev.direction(folder)
    trials = []
    for i, batch in enumerate(seq):
        b, rb = [port.base.batch(lm, x) for x in (batch, batch[-17:] + batch[:-17])]
        b.pop("initial")
        rb.pop("initial")
        trials.append({"b": (b, rb), "n": i, "calls": []})
    clock = time.monotonic()
    with patch.object(old.g.base.fold, "Fold", old.PrefixFold):
        for depth in (38, 39):
            layer = lm.layers[depth]
            layer.mlp.experts = port.grid.Grid(st.raw_experts(source, index, depth))
            for i, t in enumerate(trials):
                if depth == 38:
                    x = pre.restore(folder, job, i, start["rows"][i])
                    t.update(source=x, roll=x.roll(17, 0))
                    if i % 2:
                        early(layer, trials[i - 1 : i + 1], v)
                else:
                    terminal(layer, lm, head, t, job)
                print("verified", depth, i + 1, flush=True)
            st.release(layer)
            st.progress(depth, clock)
    out = {
        "spec": p.spec(),
        "job": job,
        "prefix": pre.sha(prefix),
        "rows": [t["out"] for t in trials],
        "weights": weights,
        "undo_layers": 2,
        "permutation_layers": 2,
    }
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
