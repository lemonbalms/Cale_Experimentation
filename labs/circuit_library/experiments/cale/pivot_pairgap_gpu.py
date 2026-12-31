"""Trace the same 2/3 lesions and expert-ID substitutions through real Qwen operations."""

import json
from hashlib import sha256

import torch

from experiments.cale import bank_kernel, full, lab_plan, preflight
from experiments.cale import pivot_pairgap as p
from experiments.cale import pivot_routeatom_gpu as routes
from experiments.cale.causal_stats import check

g = routes.g
tip, patch = g.prev.tip, g.prev.patch


def add(a, b, c):
    """Two single lesions minus the uncut state. The joint result is never used."""
    return (a.double() + b.double() - c.double()).to(a.dtype)


def predict(rows, key):
    return add(rows[1][key], rows[2][key], rows[0][key])


def record(log, site, rows, keys):
    def flat(k):
        return torch.cat([rows[k][name].double().flatten(1) for name in keys], 1)

    a, b, c, d = map(flat, range(4))
    diff = b + c - a - d
    log[site] = torch.stack([x.square().sum(-1) for x in (d - a, diff)], 1).tolist()


def blend(base, ones):
    return (base.double() + sum(y.double() - base.double() for y in ones)).to(
        base.dtype
    )


def expert_paths(ex, terms, mixed):
    from transformers.integrations.moe import _weighted_sum

    formula = p.old.RULES["heads"]
    check(tuple(formula) == p.old.TERMS, "head terms")

    def total(key):
        return g.combine(terms, formula, key)

    res, shared, gain = map(total, ("res", "shared", "gain"))
    check(res.equal(mixed["res"]) and gain.equal(mixed["gain"]), "mixed operands")

    def write(values):
        acc = sum(values[k].double() * c for k, c in formula.items())
        return res + g.product(acc.to(shared.dtype) + shared, gain)

    start, finish, detail = {}, {}, {}
    masks = []
    weights = mixed["w"].contiguous()
    for k in formula:
        row = terms[k]
        x = row["x"].contiguous()
        ids = row["ids"].contiguous()
        target = routes.crossed(ids, mixed["ids"])[0]
        masks.append(target != ids)
        raw = bank_kernel.grid(ex, x, ids)
        goal = bank_kernel.grid(ex, x, target)

        def reduce(a, weights=weights, dtype=x.dtype):
            return _weighted_sum(a, weights).to(dtype)

        start[k] = reduce(raw)
        finish[k] = reduce(goal)
        check(
            start[k].equal(g.tally.fixed(ex, x, ids, weights))
            and finish[k].equal(g.tally.fixed(ex, x, target, weights)),
            "rank replay",
        )
        singles = []
        rewind = goal.clone()
        for j in range(8):
            one = raw.clone()
            one[:, j] = goal[:, j]
            singles.append(reduce(one))
            rewind[:, j] = raw[:, j]
        check(rewind.equal(raw) and reduce(rewind).equal(start[k]), "expert restore")
        detail[k] = singles
    out = {"heads.weights": write(start), "member": write(finish)}
    out["term"] = write({k: blend(start[k], detail[k]) for k in formula})
    for k in formula:
        for j, value in enumerate(detail[k]):
            out[f"one.{k}.{j}"] = write({**start, k: value})
    out["sumExit"] = blend(out["heads.weights"], [out[f"one.{s}"] for s in p.old.SLOTS])
    check(
        set(out) == {*p.EXPERT, *("one." + s for s in p.old.SLOTS)},
        "slot coverage",
    )
    return out, torch.stack(masks, 1)


def masks(x):
    check(x.shape[-2:] == (32, 128), "read shape")
    states = [x]
    for low, high in ((2, 3), (3, 4), (2, 4)):
        a = x.clone()
        a[:, low:high] = 0
        states.append(a)
    check(
        add(states[1], states[2], states[0]).equal(states[3]),
        "zero preprojection interaction",
    )
    return states


def stage38(layer, args, x, h, t):
    high, v = g.ref.projected(layer, args, h)
    cuts = masks(v)

    def run(send, proj=None, **kw):
        log = {}

        def hook(_, inputs, y):
            check(not log and tip(inputs[0]).equal(send.flatten(1)), "delivered read")
            log["projection"] = tip(y)
            if proj is not None:
                return patch(y, proj)

        with layer.linear_attn.out_proj.register_forward_hook(hook):
            obs, out = g.capture(layer, args, h, v, send, **kw)
        check(out[:, :63].equal(high[:, :63]), "only last position")
        return log | obs

    rows = [run(send) for send in cuts]
    check(rows[0]["exit"].equal(high[:, 63]), "uncut")
    states = {k: row["exit"] for k, row in zip(p.CUTS, rows, strict=True)}
    log = t["distance"] = {}
    fields = ("x", "res", "gain")
    for name, keys in (
        ("projection", ("projection",)),
        ("att38", ("pre",)),
        ("mix38", fields),
        ("exit38", ("exit",)),
    ):
        record(log, name, rows, keys)
    states["projection"] = run(v, proj=predict(rows, "projection"))["exit"]
    states["att38"] = run(v, pre=predict(rows, "pre"))["exit"]
    states["mix38"] = run(v, mix={k: predict(rows, k) for k in fields})["exit"]
    states["exit38"] = predict(rows, "exit")
    restored = run(v, proj=rows[3]["projection"])
    check(
        all(restored[k].equal(z) for k, z in rows[3].items() if k != "projection"),
        "joint reinsertion",
    )
    # Recover the earlier recipe from the same source and high final state.
    a = x.clone()
    a[:, 63] = h[:, 63]
    _, u = g.ref.projected(layer, args, a)
    sent = {
        "1": u,
        "h2": g.pair.splice(u, v, "h2"),
        "h3": g.pair.splice(u, v, "h3"),
        "9": g.pair.splice(v, u, "p2"),
    }
    terms = {k: g.capture(layer, args, a, u, sent[k])[0] for k in p.old.TERMS}
    operand = {k: g.combine(terms, p.old.RULES["heads"], k) for k in fields}
    mixed = g.capture(layer, args, a, u, u, mix=operand)[0]
    variants, active = expert_paths(layer.mlp.experts.ex, terms, mixed)
    states.update(variants)
    t["changes"] = active.tolist()
    t["high38"] = high[:, 60:].contiguous().cpu()
    t["paths"] = {k: z.cpu() for k, z in states.items()}


def stage39(layer, args, x, t):
    high = x.clone()
    high[:, 60:] = t.pop("high38").cuda()
    last = t.pop("paths")
    rows = []
    paths = {}
    for name, value in last.items():
        z = high.clone()
        z[:, 63] = value.cuda()
        if name in p.CUTS:
            seen = {}
            with g.prev.enter(layer, seen, {}):
                out = g.g.st.forward(layer, args, z)
            rows.append({"att": seen["att"], "exit": tip(out)})
        else:
            out = g.g.st.forward(layer, args, z)
        paths[name] = tip(out)
    check(tuple(last)[:4] == p.CUTS, "four endpoints")
    ordinary = g.g.st.forward(layer, args, high)
    check(tip(ordinary).equal(paths["15"]), "unchanged high")
    for tag, new in (("att39", predict(rows, "att")), ("restore", rows[3]["att"])):
        seen = {}
        with g.prev.enter(layer, seen, {"att": new}):
            out = g.g.st.forward(layer, args, high)
        check(
            seen["att"].equal(rows[0]["att"]) and out[:, :63].equal(ordinary[:, :63]),
            "39 replay",
        )
        if tag == "restore":
            check(tip(out).equal(rows[3]["exit"]), "39 restore")
        else:
            paths[tag] = tip(out)
    paths["exit39"] = predict(rows, "exit")
    for tag, key in (("att39", "att"), ("exit39", "exit")):
        record(t["distance"], tag, rows, (key,))
    return paths


def summarize(logits, ids):
    fixed = torch.tensor([ord(c) - 33 for c in p.LETTERS], device=logits.device)
    return torch.cat([g.g.capture.scores(logits, ids), logits[:, fixed].float()], 1)


def output(lm, head, t, n, job, fresh, paths):
    ids = torch.tensor(p.labels(job, n, fresh), device="cuda")
    paths["native"] = t["states"]["clean"][:, 63].contiguous().cuda()
    mixed = {k: lm.hyper_connection_mixer(x[:, None]) for k, x in paths.items()}
    states = [{"z": mixed[k]} for k in p.CUTS]
    record(t["distance"], "mixer", states, ("z",))
    mixed["mixer"] = predict(states, "z")
    check(set(mixed) == set(p.ARMS) and tuple(t["distance"]) == p.SITES, "sites")
    gold = ids[:, 0]
    selected = torch.stack((gold, torch.full_like(gold, 32)), 1)
    weights = head.weight[selected].double()
    scores = []
    dot = []
    cumulative = None
    for name in p.ARMS:
        z = mixed[name]
        y = head(z).squeeze(1)
        if name == "native":
            check(
                y.equal(g.g.capture.old.raw(lm, head, paths[name])), "unaltered readout"
            )
            digest = g.g.g.pre.digest(y)
        if name in p.CUTS[:3]:
            if name == "15":
                cumulative = -y.double()
            else:
                cumulative += y.double()
        scores.append(summarize(y, ids))
        pair = (z.double() * weights).sum(-1)
        if head.bias is not None:
            pair = pair + head.bias[selected].double()
        dot.append(pair)
    # Rank all vocabulary items before storing top2. BF16 sums fit exactly in FP32
    # here; keep the FP64 values for comparisons and validate the stored columns.
    z = summarize(cumulative, ids)
    check(
        z[:, [0, 9]].double().equal(cumulative.gather(1, selected)),
        "additive score precision",
    )
    t["out"] = {
        "ids": ids.tolist(),
        "nativeHash": digest,
        "scores": torch.stack(scores).tolist(),
        "additive": z.tolist(),
        "dot": torch.stack(dot).tolist(),
        "distance": t.pop("distance"),
        "changes": t.pop("changes"),
    }


@torch.inference_mode()
def run(dest, packed, source, folder, job, fresh):
    check(dest.name == "pivot-826" and folder.is_dir(), "study")
    path = dest / f"chain-{int(fresh)}-{job}.json"
    check(
        not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-pairgap-inputs.json"),
        "manifest",
    )
    tokens = preflight.read(p.ROOT / "pivot-pairgap-tokens.json")[int(fresh)][job]
    earlier = (p.ROOT / f"pivot-816/chain-{job}.json").read_bytes()
    digest = sha256(earlier).hexdigest()
    ref = json.loads(earlier)
    del earlier
    check(
        ref["spec"] == p.old.spec()
        and ref["job"] == job
        and ref["artifact"] == p.old.bundle.SHA,
        "parent",
    )
    tool = p.old.bundle.Intervention(p.ROOT / "pivot-745" / p.old.bundle.NAME)
    counts = []
    n = 0

    def inputs(tok):
        seq = p.encode(tok, job, fresh)
        check(lab_plan.digest(seq) == tokens, "prompt identity")
        return seq

    def step(layer, lm, head, i, t):
        nonlocal n
        j = n % p.N
        check(n // p.N == i and (layer.ple is not None) == (i == 1), "layer")
        n += 1
        if j == 0:
            layer.mlp.experts = g.g.grid.Fold(layer.mlp.experts.ex)
        x = t["states"]["clean"].cuda()
        b, rb = t["b"]
        y = g.g.st.forward(layer, b, x)
        roll = g.g.st.forward(layer, rb, t["roll"])
        check(y.roll(17, 0).equal(roll), "permutation")
        t["states"]["clean"] = y.cpu()
        t["roll"] = roll.cpu()
        del roll
        if 34 <= i <= 38:
            if i == 34:
                h = tool.apply(x, layer=34, direction="toCapital")
                h[:, 59] = x[:, 59]
            else:
                h = x.clone()
                h[:, 60:] = t.pop("high").cuda()
            if i < 38:
                out = g.g.st.forward(layer, b, h)
                check(out[:, :60].equal(y[:, :60]), "prefix")
                t["high"] = out[:, 60:].contiguous().cpu()
            else:
                stage38(layer, b, x, h, t)
        elif i == 39:
            paths = stage39(layer, b, x, t)
            output(lm, head, t, j, job, fresh, paths)
            if not fresh:
                old = ref["rows"][j + 1]
                check(
                    old["nativeHash"] == t["out"]["nativeHash"]
                    and old["ids"] == t["out"]["ids"],
                    "replay",
                )
                for k, s in zip(p.ARMS, t["out"]["scores"], strict=True):
                    if k in p.old.ARMS:
                        check(
                            s == old["scores"][p.old.ARMS.index(k)],
                            "retrospective " + k,
                        )
        check(y.equal(g.g.st.forward(layer, b, x)), "unhook")
        if j == p.N - 1:
            ex = layer.mlp.experts
            check(
                ex.calls == p.CALLS[i] and ex.full == 1 and ex.audits == ex.calls - 1,
                "expert coverage",
            )
            counts.append([ex.calls, ex.full, ex.audits, ex.fallback])
            print("completed", i, flush=True)

    result = g.g.port.compute(packed, source, job, step, prompts=inputs)
    check(
        n == 40 * p.N
        and result["tokens"] == tokens
        and all(result[k] == ref[k] for k in ("prior", "source", "weights")),
        "checkpoint",
    )
    result.update(
        fresh=fresh,
        parent=digest,
        spec=p.spec(),
        undo_layers=40,
        fold=counts,
        artifact=p.old.bundle.SHA,
    )
    full.atomic(path, json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", fresh, job, flush=True)


if __name__ == "__main__":
    parser = g.g.port.cli.cli()
    parser.add_argument("panel", choices=["replay", "new"])
    kwargs = vars(parser.parse_args())
    fresh = kwargs.pop("panel") == "new"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**kwargs, fresh=fresh)
