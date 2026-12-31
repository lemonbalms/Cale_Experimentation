"""Factor the last MLP write at layer 38, including scored counterfactual routes."""

import json
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_readstage_gpu as prev
from experiments.cale import pivot_routesplit as p
from experiments.cale import pivot_tally_gpu as tally
from experiments.cale.causal_stats import check

g, ref, pair = prev.g, prev.ref, prev.old.prev


def product(total, gain):
    return (total[:, None] * gain[:, :, None]).flatten(1)


def combine(bank, formula, name):
    check("15" not in formula and sum(formula.values()) == 1, "proper subsets")
    first = bank[next(iter(formula))][name]
    return sum(bank[k][name].double() * w for k, w in formula.items()).to(first.dtype)


def routed(ex, row, other=None, which="fixed"):
    other = row if other is None else other
    ids = (row if which == "weights" else other)["ids"]
    weights = (row if which == "ids" else other)["w"]
    return tally.fixed(
        ex, row["x"].contiguous(), ids.contiguous(), weights.contiguous()
    )


def decompose(ex, bank, rule, mixed):
    formula = p.RULES[rule]

    def total(name):
        return combine(bank, formula, name)

    def write(mlp):
        return total("res") + product(mlp, total("gain"))

    def merge(learned):
        return write(learned + total("shared"))

    check(
        all(mixed[k].equal(total(k)) for k in ("x", "res", "gain")), "mixer injection"
    )
    result = {
        "mix": mixed["exit"],
        "expert": merge(total("routed")),
        "mlp": write(total("mlp")),
        "inject": total("res") + total("inject"),
        "exit": total("exit"),
    }
    one = bank["1"]
    for label in ("fixed", "ids", "weights", "fixed1"):
        chosen = one if label == "fixed1" else mixed
        rows = {k: {"value": routed(ex, bank[k], chosen, label)} for k in formula}
        result[label] = merge(combine(rows, formula, "value"))
    base = routed(ex, mixed, one) + mixed["shared"]
    result["mix1"] = write(base)
    return result


def capture(layer, args, a, u, send, *, pre=None, mix=None):
    log = {}

    def before(_, inputs):
        v = inputs[0]
        if pre is not None:
            v = prev.patch(v, pre)
        log["pre"] = prev.tip(v)
        return (v,)

    def hyper(_, inputs, out):
        if mix is not None:
            out = tuple(
                prev.patch(v, mix[k])
                for v, k in zip(out, ("x", "res", "gain"), strict=True)
            )
        for k, v in zip(("x", "res", "gain"), out, strict=True):
            log[k] = prev.tip(v)
        return out

    def experts(_, inputs, out):
        x, idx, w = inputs
        check(prev.tip(x).equal(log["x"]), "exact mixed input")
        log.update(ids=prev.tip(idx), w=prev.tip(w), routed=prev.tip(out))

    def collect(key):
        def hook(_, inputs, out):
            log[key] = prev.tip(out)

        return hook

    mlp = layer.mlp
    with ExitStack() as stack:
        stack.enter_context(
            layer.mlp_hyper_connection.register_forward_pre_hook(before)
        )
        for op, hook in (
            (layer.mlp_hyper_connection, hyper),
            (mlp.experts, experts),
            (mlp, collect("mlp")),
            (mlp.shared_expert, collect("value")),
            (mlp.shared_expert_gate, collect("gate")),
        ):
            stack.enter_context(op.register_forward_hook(hook))
        out, _ = ref.projected(layer, args, a, expected=u, send=send)
    log["shared"] = log.pop("value") * log.pop("gate").sigmoid()
    log["inject"] = product(log["mlp"], log["gain"])
    log["exit"] = prev.tip(out)
    check(
        (log["shared"] + log["routed"]).equal(log["mlp"])
        and (log["res"] + log["inject"]).equal(log["exit"])
        and routed(mlp.experts.ex, log).equal(log["routed"]),
        "BF16 route and injection replay",
    )
    return log, out


def lesion(layer, args, x, natural, source, saved, k):
    projection = layer.linear_attn.out_proj
    records = []

    def edit(module, inputs, out):
        check(
            not records and module.bias is None and module.weight.equal(source),
            "projection",
        )
        z = inputs[0]
        # Re-execute on a full grid for identical BF16 GEMM shape. Deliver position 63 only.
        with pair.lesion(module.weight, source, k, saved):
            cut = F.linear(z, module.weight)
        low, high = pair.p.EDIT[k]
        blocked = z.clone()
        blocked[..., 128 * low : 128 * high] = 0
        check(
            F.linear(blocked, module.weight).equal(cut) and module.weight.equal(source),
            "zero equivalence",
        )
        records.append(True)
        return prev.patch(out, prev.tip(cut))

    with projection.register_forward_hook(edit):
        out = g.st.forward(layer, args, x)
    check(
        len(records) == 1 and out[:, :63].equal(natural[:, :63]), "scoped weight switch"
    )
    return prev.tip(out)


def signature(row):
    return {"ids": row["ids"].tolist(), "weights": row["w"].tolist()}


def cross(
    layer, args, x, y, h, mean, info, path, t, columns, folder, job, *, p=p, extend=None
):
    lo, _ = ref.projected(layer, args, x)
    check(lo.equal(y), "natural")
    a = x.clone()
    a[:, -1] = h[:, -1]
    low, u = ref.projected(layer, args, a)
    high, v = ref.projected(layer, args, h)
    if not mean:
        mean.extend(prev.old.archive(v.double() - u.double(), path))
        source = layer.linear_attn.out_proj.weight.clone()
        saved, disk = pair.archive(source, folder / f"cols-{job}.bf16")
        columns.extend((source, saved, disk))
    source, saved, _ = columns
    sent, geo = prev.vectors(u, v, mean[0])
    info.append(geo.tolist())
    table = {"high": high[:, 60:].contiguous().cpu()}
    bank = {}
    for k in p.BASE:
        event, out = capture(layer, args, a, u, sent[k])
        check(out[:, :-1].equal(low[:, :-1]), "isolated read")
        bank[k] = event
        table[k] = event["exit"].cpu()
    check(
        bank["1"]["exit"].equal(low[:, -1]) and bank["15"]["exit"].equal(high[:, -1]),
        "baseline or joint",
    )
    check(
        all(z.equal(bank["undo"][k]) for k, z in bank["1"].items()),
        "restore all fields",
    )
    for key in p.LESIONS:
        side, k = key.split(".")
        value, expect = (x, y) if side == "clean" else (h, high)
        table[key] = lesion(layer, args, value, expect, source, saved, k).cpu()
    check(table["high.p2"].equal(table["8"]), "physical scope vs activation cut")
    restored = g.st.forward(layer, args, h)
    check(
        restored.equal(high) and layer.linear_attn.out_proj.weight.equal(source),
        "reload high",
    )
    table["reinstall"] = prev.tip(restored).cpu()
    t["routers"] = {k: signature(row) for k, row in bank.items()}
    for rule, formula in p.RULES.items():
        early, _ = capture(layer, args, a, u, u, pre=combine(bank, formula, "pre"))
        mixed, _ = capture(
            layer,
            args,
            a,
            u,
            u,
            mix={key: combine(bank, formula, key) for key in ("x", "res", "gain")},
        )
        t["routers"][rule] = signature(mixed)
        stages = decompose(layer.mlp.experts.ex, bank, rule, mixed)
        if extend is not None and rule == "heads":
            extra = extend(layer.mlp.experts.ex, bank, mixed, stages)
            check(not table.keys() & extra.keys(), "extra keys")
            table.update({k: v.cpu() for k, v in extra.items()})
        stages["pre"] = early["exit"]
        check(set(stages) == set(p.STAGES + p.ROUTES), "stage list")
        for label, values in stages.items():
            table[f"{rule}.{label}"] = values.cpu()
    restored, _ = capture(layer, args, a, u, u, mix=bank["15"])
    check(
        all(restored[k].equal(z) for k, z in bank["15"].items() if k != "pre"),
        "restore joint from mixed fields",
    )
    return table


def finish(layer, args, x, y, table):
    high = x.clone()
    high[:, 60:] = table.pop("high").cuda()
    clean = g.st.forward(layer, args, x)
    check(clean.equal(y), "clean replay")
    paths = {"clean": prev.tip(clean)}
    for key, state in table.items():
        z = (x if key.startswith("clean.") else high).clone()
        z[:, -1] = state.cuda()
        if key == "15":
            check(z.equal(high), "unchanged high trajectory")
        paths[key] = prev.tip(g.st.forward(layer, args, z))
    for a, b in (("15", "reinstall"), ("1", "undo"), ("8", "high.p2")):
        check(paths[a].equal(paths[b]), "successful restore")
    return paths


def emit(lm, head, t, job, *, p=p):
    ids = torch.tensor(p.labels(job, t["n"]), device="cuda")
    fixed = torch.tensor([ord(c) - 33 for c in p.LETTERS], device="cuda")
    paths = t.pop("paths")
    paths["native"] = t["states"]["clean"][:, -1].contiguous().cuda()
    check(set(paths) == set(p.ARMS), "coverage")
    scores = []
    for k in p.ARMS:
        y = g.capture.old.raw(lm, head, paths[k])
        if k == "native":
            digest = g.g.pre.digest(y)
        scores.append(torch.cat([g.capture.scores(y, ids), y[:, fixed].float()], 1))
    t["out"] = {
        "ids": ids.tolist(),
        "nativeHash": digest,
        "scores": torch.stack(scores).tolist(),
        "routers": t.pop("routers"),
    }


@torch.inference_mode()
def run(
    dest, packed, source, folder, job, *, p=p, number=811, tag="routesplit", extend=None
):
    path = dest / f"chain-{job}.json"
    check(
        dest.name == f"pivot-{number}"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / f"pivot-{tag}-inputs.json"),
        "manifest",
    )
    tokens = preflight.read(p.ROOT / f"pivot-{tag}-tokens.json")[job]
    file = p.ROOT / "pivot-745" / p.bundle.NAME
    tool = p.bundle.Intervention(file)
    mean, info, columns = [], [], []
    evidence = folder / f"basis-{job}.fp32"
    anchor = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    counts = []
    n = 0

    def inputs(tok):
        seq = p.encode(tok, job)
        check(lab_plan.digest(seq) == tokens, "tokens")
        return seq

    def step(layer, lm, head, i, t):
        nonlocal n
        j = n % p.N
        check(n // p.N == i and (layer.ple is not None) == (i == 1), "layer order")
        n += 1
        if not j:
            layer.mlp.experts = g.grid.Fold(layer.mlp.experts.ex)
        t["n"] = j
        x = t["states"]["clean"].cuda()
        args, rb = t["b"]
        y = g.st.forward(layer, args, x)
        r = g.st.forward(layer, rb, t["roll"])
        check(y.roll(17, 0).equal(r), "permutation")
        t["states"]["clean"] = y.cpu()
        t["roll"] = r.cpu()
        del r
        if 34 <= i <= 38:
            if i == 34:
                h = tool.apply(x, layer=34, direction="toCapital")
                h[:, 59] = x[:, 59]
            else:
                h = x.clone()
                h[:, 60:] = t.pop("high").cuda()
            if i < 38:
                u = g.st.forward(layer, args, h)
                check(u[:, :60].equal(y[:, :60]), "unchanged prefix")
                t["high"] = u[:, 60:].contiguous().cpu()
            else:
                t["table"] = cross(
                    layer,
                    args,
                    x,
                    y,
                    h,
                    mean,
                    info,
                    evidence,
                    t,
                    columns,
                    folder,
                    job,
                    p=p,
                    extend=extend,
                )
        elif i == 39:
            t["paths"] = finish(layer, args, x, y, t.pop("table"))
        check(g.st.forward(layer, args, x).equal(y), "restored")
        if i == 39:
            emit(lm, head, t, job, p=p)
        if j == p.N - 1:
            ex = layer.mlp.experts
            check(
                ex.calls == p.CALLS[i] and ex.audits == ex.calls - 1 and ex.full == 1,
                "experts",
            )
            counts.append([ex.calls, ex.full, ex.audits, ex.fallback])
            print("completed", i, flush=True)

    report = g.port.compute(packed, source, job, step, prompts=inputs)
    check(
        n == 40 * p.N
        and report["tokens"] == tokens
        and all(report[k] == anchor[k] for k in ("source", "weights", "prior")),
        "checkpoint",
    )
    check(
        len(mean) == 2
        and len(info) == p.N
        and report["weights"]["source38"]
        == "4ba3386f55e836b3ffb1dcaeb21193b02972d995ef3e4f8ac189d495679592f0",
        "weight binding",
    )
    report.update(
        archive=mean[1],
        columns=columns[2],
        geometry=info,
        spec=p.spec(),
        undo_layers=40,
        fold=counts,
        artifact=p.bundle.SHA,
    )
    full.atomic(path, json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
